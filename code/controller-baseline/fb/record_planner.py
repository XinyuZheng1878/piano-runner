"""Record the whole-phrase rule planner (shadow-plan/phrase.py, PhrasePlanner) as action-labelled FB experts.

Same file format as fb/record_expert.py (obs, next_obs, ach, act, score, next_score, ep, f1, clip), same env
(seg_env, FB WEIGHTS, finger_ahead) and views, so train_fb.py --experts reads them like the SAC recordings.
Episodes alternate clean / noisy execution (the planner is closed-loop, so noisy episodes show recoveries).
A clip is kept only if its clean episode reaches F1 >= --min-f1; of a kept clip, only episodes with F1 >= --min-f1
are written. Every clip tried gets a row in <out>/summary_<shard>.tsv.

usage: python fb/record_planner.py --clips out/clips.json --exclude-pieces out/eval_clips.json --out <dir> \
           [--shard 0 --shards 16] [--episodes 2] [--noise 0.1] [--min-f1 0.7] [--planner phrase3:Phrase3]
--planner module:Class picks the controller (default phrase:PhrasePlanner); it is built with no arguments (its recorded defaults).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import seg_env as E
from fb.piano_env import FBView, WEIGHTS


def play(env, view, ctl, sigma, rng):
    full, _ = env.reset(); view.reset_view(); ctl.reset(env); o, _, s = view(full)
    rec = {k: [] for k in ("obs", "next_obs", "ach", "act", "score", "next_score")}
    done = False; tp = fp = fn = 0
    while not done:
        want = s[0] > 0.5
        act = np.asarray(ctl.act(), np.float32)
        if sigma:
            act = np.clip(act + sigma * rng.standard_normal(act.shape), -1, 1).astype(np.float32)
        rec["act"].append(act); rec["score"].append(s.astype(np.uint8))
        full, _, te, tr, _ = env.step(act); done = te or tr
        o2, ach, s = view(full)
        rec["obs"].append(o); rec["next_obs"].append(o2); rec["ach"].append(ach); rec["next_score"].append(s.astype(np.uint8)); o = o2
        on = ach > 0.5; tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
    p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return rec, 2 * p * rc / max(p + rc, 1e-9)


def record_clip(c, ci, episodes, noise, min_f1, seed, planner="phrase:PhrasePlanner"):
    import importlib
    mod, cls = planner.split(":"); PhrasePlanner = getattr(importlib.import_module(mod), cls)
    env = E.make_seg_env([c], seed=seed, weights=WEIGHTS, finger_ahead=True); view = FBView(env)
    ctl = PhrasePlanner(); rng = np.random.default_rng(seed + ci); eps, f1s = [], []
    for ep in range(episodes):
        rec, f1 = play(env, view, ctl, 0.0 if ep % 2 == 0 else noise, rng); f1s.append(f1)
        if ep == 0 and f1 < min_f1:
            break
        if f1 >= min_f1:
            eps.append(rec)
    env.close() if hasattr(env, "close") else None
    return eps, f1s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-pieces", default="", help="eval set json: its pieces are never recorded")
    ap.add_argument("--only", default="", help="comma-separated clip indices (default: all clips not excluded)")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=2); ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--min-f1", type=float, default=0.7); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--planner", default="phrase:PhrasePlanner", help="module:Class of the controller (shadow-plan)")
    a = ap.parse_args(argv)
    clips = json.load(open(a.clips))["clips"]
    held = {c["file"] for c in json.load(open(a.exclude_pieces))["clips"]} if a.exclude_pieces else set()
    idx = [int(x) for x in a.only.split(",")] if a.only else [i for i, c in enumerate(clips) if c["file"] not in held]
    idx = [i for i in idx if clips[i]["file"] not in held][a.shard::a.shards]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ = open(out / f"summary_{a.shard}.tsv", "a")
    done = {int(l.split("\t")[0]) for l in open(out / f"summary_{a.shard}.tsv") if l[0].isdigit()}
    for ci in idx:
        if ci in done:
            continue
        t0 = time.time()
        try:
            eps, f1s = record_clip(clips[ci], ci, a.episodes, a.noise, a.min_f1, a.seed, a.planner)
        except Exception as e:  # one bad clip must not stop the shard
            summ.write(f"{ci}\t{clips[ci]['file']}\terror\t{type(e).__name__}: {e}\n"); summ.flush(); continue
        if eps:
            cat = lambda k, dt: np.array([x for r in eps for x in r[k]], dt)
            ep_id = np.concatenate([np.full(len(r["obs"]), i, np.int32) for i, r in enumerate(eps)])
            np.savez_compressed(out / f"planner_{ci}.npz", obs=cat("obs", np.float32), next_obs=cat("next_obs", np.float32),
                                ach=cat("ach", np.uint8), act=cat("act", np.float32), score=cat("score", np.uint8),
                                next_score=cat("next_score", np.uint8), ep=ep_id,
                                f1=np.array([f for f in f1s if f >= a.min_f1]), clip=ci)
        summ.write(f"{ci}\t{clips[ci]['file']}\t{'kept' if eps else 'below'}\t" + ",".join(f"{f:.4f}" for f in f1s)
                   + f"\t{len(eps)}\t{time.time() - t0:.0f}\n"); summ.flush()
        print(json.dumps(dict(clip=ci, f1=[round(f, 4) for f in f1s], kept=len(eps), s=round(time.time() - t0))), flush=True)


if __name__ == "__main__":
    main()
