"""Hand-likeness as distance to clean human posture (replaces the correct-vs-wrong classifier, whose labels were tied
to recording sessions).

Features: palm-relative hand shape (fb/hand_fk.py HandFK.features: finger joints, their change, palm-frame fingertips and
their change), summarised over 1 s windows (20 frames, stride 10) as mean + std, standardised by the reference.
Reference: windows of every clean human take (posture_kind != 错误) of all sessions.
Score of a clip = median over its windows of the mean distance to the k nearest reference windows, divided by
sqrt(dims). Lower = closer to how people hold their hands.

check: leave-one-session-out sanity: held-out clean human takes must score clearly closer than the SAC expert rollouts
(reference built without the held-out session for both).
score: FB eval rollouts (rollouts/eval_<t>.npz) -> per clip distance, wrong / adjacent-wrong rate, jerk; optional
paired comparison of two runs on the same clips.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from fb.hand_fk import HandFK
from fb.handlike import _windows, load_human, motion_metrics

WIN, STRIDE, K, N_REF = 20, 10, 5, 20000
# window columns (mean block then std block of the 148 per-frame features; per hand q 0:22, dq 22:44, tip 44:59, dtip 59:74)
_F = [(h * 74 + lo, h * 74 + hi) for h in range(2) for lo, hi in ((0, 22), (44, 59))]          # posture: q, palm tips
_M = [(h * 74 + lo, h * 74 + hi) for h in range(2) for lo, hi in ((22, 44), (59, 74))]         # motion: dq, tip change
BLOCKS = {"all": None,
          "posture": np.concatenate([np.arange(o + lo, o + hi) for o in (0, 148) for lo, hi in _F]),
          "motion": np.concatenate([np.arange(o + lo, o + hi) for o in (0, 148) for lo, hi in _M])}


def episode_windows(fk, obs, ep, win=WIN, stride=STRIDE):
    """-> list of (windows, ) per episode (episodes shorter than one window give one whole-episode row)."""
    feat = fk.features(np.asarray(obs, np.float32)[:, :104]).detach().cpu().numpy()
    out = []
    for e in np.unique(ep):
        f = feat[ep == e]
        x = _windows(f, np.zeros(len(f), int), win, stride)
        out.append(x if len(x) else np.concatenate([f.mean(0), f.std(0)])[None].astype(np.float32))
    return out


class Reference:
    def __init__(self, x, n_ref=N_REF, seed=0):
        x = np.asarray(x, np.float64)
        self.mean = x.mean(0); self.std = x.std(0); self.std[self.std < 1e-6] = 1.0
        if len(x) > n_ref:
            x = x[np.random.default_rng(seed).choice(len(x), n_ref, replace=False)]
        self.x = torch.as_tensor((x - self.mean) / self.std, dtype=torch.float32)

    def dist(self, w, k=K, cols=None):
        """windows (n, d) -> (n,) mean distance to the k nearest reference windows / sqrt(d), on columns cols."""
        z = torch.as_tensor((np.asarray(w, np.float64) - self.mean) / self.std, dtype=torch.float32)
        z = torch.nan_to_num(z, nan=0.0, posinf=50.0, neginf=-50.0)
        x = self.x
        if cols is not None:
            c = torch.as_tensor(cols); z, x = z[:, c], x[:, c]
        out = []
        for i in range(0, len(z), 2000):
            d = torch.cdist(z[i:i + 2000], x)
            out.append(d.topk(k, largest=False).values.mean(1))
        return (torch.cat(out) / np.sqrt(z.shape[1])).numpy()

    def clip_score(self, w, block="all"):
        return float(np.median(self.dist(w, cols=BLOCKS[block])))


def _session(path):
    return re.sub(r"_有误$", "", Path(path).parent.name)


def _auc(neg, pos):
    """P(pos > neg): pos = robot distances, neg = human distances."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    return float(((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean()))


def _boot(v, n=2000):
    v = np.asarray(v, float)
    if not len(v):
        return [float("nan")] * 2
    m = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def check(human_dirs, expert_dirs, out, model_out=None):
    fk = HandFK.from_env()
    takes = load_human(human_dirs)
    rows = []                                                   # (session, label, windows)
    for t in takes:
        for w in episode_windows(fk, t["obs"], t["ep"]):
            rows.append((_session(t["path"]), t["label"], w))
    sac = []
    for d in expert_dirs:
        for p in sorted(Path(d).glob("*.npz")):
            z = np.load(p); sac += episode_windows(fk, z["obs"], z["ep"])
    sessions = sorted({s for s, l, _ in rows if l == 0})
    report = []; pool = {b: ([], [], []) for b in BLOCKS}
    for s in sessions:
        ref = Reference(np.concatenate([w for ss, l, w in rows if l == 0 and ss != s])); row = dict(session=s)
        for b in BLOCKS:
            h = [ref.clip_score(w, b) for ss, l, w in rows if l == 0 and ss == s]
            wr = [ref.clip_score(w, b) for ss, l, w in rows if l == 1 and ss == s]
            r = [ref.clip_score(w, b) for w in sac]
            sfx = "" if b == "all" else "_" + b
            row.update({"n_clean": len(h), "n_wrong": len(wr), "clean_median" + sfx: float(np.median(h)),
                        "wrong_median" + sfx: float(np.median(wr)) if wr else None, "sac_median" + sfx: float(np.median(r)),
                        "auc_sac_vs_clean" + sfx: _auc(h, r)})
            pool[b][0].extend(h); pool[b][1].extend(r); pool[b][2].extend(wr)
        report.append(row)
    ok = all(x["sac_median"] > x["clean_median"] for x in report)
    pooled = _auc(pool["all"][0], pool["all"][1])
    blocks = {b: dict(pooled_auc_sac_vs_clean=_auc(h, r), clean_median=float(np.median(h)), sac_median=float(np.median(r)),
                      wrong_median=float(np.median(wr)) if wr else None, auc_wrong_vs_clean=_auc(h, wr) if wr else None)
              for b, (h, r, wr) in pool.items()}
    res = dict(sessions=report, pooled_auc_sac_vs_clean=pooled, blocks=blocks, clean_median=blocks["all"]["clean_median"],
               sac_median=blocks["all"]["sac_median"], wrong_median=blocks["all"]["wrong_median"],
               every_session_sac_farther=ok, passed=bool(ok and pooled >= .9),
               rule="held-out clean human closer than SAC experts in every session, pooled AUC >= 0.9",
               win=WIN, stride=STRIDE, k=K, n_ref=N_REF)
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if model_out:                                               # final reference: all clean windows of all sessions
        ref = Reference(np.concatenate([w for _, l, w in rows if l == 0]))
        np.savez(model_out, mean=ref.mean, std=ref.std, x=ref.x.numpy())
    return res


def load_reference(path):
    z = np.load(path); ref = Reference.__new__(Reference)
    ref.mean, ref.std, ref.x = z["mean"], z["std"], torch.as_tensor(z["x"])
    return ref


def score_rollout(ref, fk, path):
    z = np.load(path); n_seen = int(z["n_seen"]); out = []
    for i, name in enumerate(z["files"]):
        obs, ach, want = z[f"obs_{i}"].astype(np.float32), z[f"ach_{i}"], z[f"want_{i}"]
        w = episode_windows(fk, obs, np.zeros(len(obs), int))[0]
        wr, ar, jerk = motion_metrics(obs, ach, want)
        out.append(dict(clip=i, file=str(name), split="seen" if i < n_seen else "unseen",
                        human_dist=ref.clip_score(w), human_dist_posture=ref.clip_score(w, "posture"),
                        human_dist_motion=ref.clip_score(w, "motion"), wrong_rate=wr, adj_wrong_rate=ar, jerk=jerk))
    return out


KEYS = ("human_dist", "human_dist_posture", "human_dist_motion", "wrong_rate", "adj_wrong_rate", "jerk")


def score(ref_path, runs, out):
    """runs: {name: [rollout npz, ...]} -> per run, per step: mean + CI per metric over unseen clips; for exactly two
    runs also the paired per-clip difference (first - second) at each common step."""
    ref, fk, res = load_reference(ref_path), HandFK.from_env(), {}
    for name, paths in runs.items():
        res[name] = {}
        for p in paths:
            step = int(re.search(r"eval_(\d+)", Path(p).name).group(1))
            clips = [c for c in score_rollout(ref, fk, p) if c["split"] == "unseen"]
            res[name][step] = dict(clips=clips, **{k: float(np.mean([c[k] for c in clips])) for k in KEYS},
                                   **{k + "_ci95": _boot([c[k] for c in clips]) for k in KEYS})
    if len(runs) == 2:
        a, b = list(runs)
        res["paired"] = {}
        for s in sorted(set(res[a]) & set(res[b])):
            ca = {c["file"]: c for c in res[a][s]["clips"]}; cb = {c["file"]: c for c in res[b][s]["clips"]}
            com = sorted(set(ca) & set(cb))
            res["paired"][s] = {k: dict(diff=float(np.mean([ca[f][k] - cb[f][k] for f in com])),
                                        ci95=_boot([ca[f][k] - cb[f][k] for f in com]), n=len(com)) for k in KEYS}
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def score_experts(ref_path, groups, out):
    """groups: {name: [dir, ...]} of expert .npz (record_expert / record_planner / human) -> per episode distance
    (overall, posture, motion) and per group medians."""
    ref, fk, res = load_reference(ref_path), HandFK.from_env(), {}
    for name, dirs in groups.items():
        rows = []
        for d in dirs:
            for p in sorted(Path(d).glob("*.npz")):
                z = np.load(p)
                for e, w in zip(np.unique(z["ep"]), episode_windows(fk, z["obs"], z["ep"])):
                    rows.append(dict(file=p.name, ep=int(e), **{b: ref.clip_score(w, b) for b in BLOCKS}))
        res[name] = dict(n_episodes=len(rows), **{f"{b}_median": float(np.median([r[b] for r in rows])) for b in BLOCKS},
                         **{f"{b}_q25_q75": [float(np.quantile([r[b] for r in rows], q)) for q in (.25, .75)] for b in BLOCKS},
                         episodes=rows)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in res.items()}, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--human", required=True); c.add_argument("--experts", required=True)
    c.add_argument("--out", required=True); c.add_argument("--model")
    s = sub.add_parser("score"); s.add_argument("--ref", required=True); s.add_argument("--out", required=True)
    s.add_argument("--run", action="append", required=True, help="name=rollout.npz,rollout.npz,...")
    e = sub.add_parser("experts"); e.add_argument("--ref", required=True); e.add_argument("--out", required=True)
    e.add_argument("--group", action="append", required=True, help="name=dir,dir,...")
    a = ap.parse_args(argv)
    if a.cmd == "experts":
        score_experts(a.ref, {g.split("=", 1)[0]: g.split("=", 1)[1].split(",") for g in a.group}, a.out); return
    if a.cmd == "check":
        r = check([Path(x) for x in a.human.split(",") if x], [Path(x) for x in a.experts.split(",") if x], a.out, a.model)
        print(json.dumps({k: v for k, v in r.items() if k != "sessions"}, ensure_ascii=False, indent=1))
        for x in r["sessions"]:
            print(x)
    else:
        runs = {r.split("=", 1)[0]: [p for p in r.split("=", 1)[1].split(",") if p] for r in a.run}
        score(a.ref, runs, a.out)


if __name__ == "__main__":
    main()
