"""plan9: plan8 best (all_c01), then rehearse in the sim and repair what failed, a few rounds.
Repairs, each from the sim log of the previous round:
  late  - a note whose key never went down near its onset: that hand's arm command is advanced by +1 step over the
          STEPS before the onset (the arm lags its command; leading it lets the hand arrive in time)
  stray - a key down that should not be: the nearest finger that is not playing a note then is lifted (MCP and
          middle joint to full extension; thumb tucked) from LIFT_PRE steps before to 1 step after
The best round (by F1) is kept.
usage (workspace root): source diag/env.sh; "$PY" piano-runner/code/rm75-plan9/repair9.py --clip 54 --mode x1 --rounds 5"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rm75-plan8")); sys.path.insert(1, str(HERE.parent / "rm75-plan7")); sys.path.insert(0, str(HERE.parents[2] / "diag"))
import plan8 as S8, diagnose as D, rm75_env as E

import os
STEPS, LIFT_PRE, MAX_LEAD, NEAR = 12, 3, 6, 0.02
DO = os.environ.get("P9_DO", "late,stray").split(",")
SIDES = ("right", "left")


def setup_best(pl):  # eval8 variant all_c01
    S8.CUT, S8.PROFILE, S8.LAG = 1, "trap", {f: (1 if f == 0 else 2) for f in range(5)}
    S8.S.F.CONT_W = 0.01; pl._ik_cache.clear()


def score(L):
    on, want = np.asarray(L["on"]), np.asarray(L["want"])
    tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
    return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)


def apply(base, info, lead, lift):
    Q = S8.Q; tgt = base.copy(); T = len(tgt)
    for side in SIDES:
        ao, _ = Q.SIDE[side]
        idx = np.minimum(np.arange(T) + lead[side], T - 1)
        tgt[:, ao:ao + 7] = base[idx, ao:ao + 7]
    for (side, f), ts in lift.items():
        _, ho = Q.SIDE[side]
        ts = sorted(ts)
        if f == 0:
            tgt[np.ix_(ts, [ho + x for x in S8.CH5[0]])] = PL.thumb_tuck[side]
        else:
            tgt[ts, ho + S8.CH5[f][1]] = 255
            tgt[ts, ho + S8.CH5[f][2]] = 255
    return tgt


def repair(L, info, lead, lift, T):
    on, want, tips = np.asarray(L["on"]), np.asarray(L["want"]), np.asarray(L["tips"])
    n_late = n_stray = 0
    busy = {}
    for side in SIDES:  # (side, finger) -> steps it plays a note
        for n in info[side]:
            busy.setdefault((side, n["finger"]), set()).update(range(max(n["t0"] - 3, 0), n["t1"] + 1))
    for side in SIDES:
        for n in info[side]:
            t0, k = n["t0"], n["key"]
            if "late" not in DO:
                continue
            if t0 >= len(on) or on[t0:min(t0 + 4, len(on)), k].any():
                continue
            a = max(t0 - STEPS, 0)
            if lead[side][a:t0 + 1].max() < MAX_LEAD:
                lead[side][a:t0 + 1] += 1; n_late += 1
    keyxy = np.c_[PL.press_x, PL.key_y]
    for t, k in (zip(*np.nonzero(on & ~want)) if "stray" in DO else ()):
        best = None
        for si, side in enumerate(SIDES):
            for f in range(5):
                if t in busy.get((side, f), ()):
                    continue
                d = np.linalg.norm(tips[t, si, f, :2] - keyxy[k])
                if d < NEAR and (best is None or d < best[0]):
                    best = (d, side, f)
        if best:
            lift.setdefault(best[1:], set()).update(range(max(t - LIFT_PRE, 0), min(t + 2, T)))
            n_stray += 1
    return n_late, n_stray


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--mode", default="x1")
    ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--out", default="diag/out_p9")
    a = ap.parse_args(); t_ = time.time()
    c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0); PL = S8.Planner8(g); setup_best(PL)
    base, info = S8.build(PL); T = len(base)
    D.KP_SCALE = 30 if a.mode == "x30" else 1
    run_mode = "ideal" if a.mode == "ideal" else "real"
    lead = {s: np.zeros(T, int) for s in SIDES}; lift = {}
    hist = []; best = None
    for r in range(a.rounds + 1):
        tgt = np.clip(apply(base, info, lead, lift), PL.lo, PL.hi)
        L = D.run(g, PL, tgt, run_mode); s = score(L)
        if best is None or s["f1"] > best["f1"]:
            best = dict(s, round=r)
        if r == a.rounds:
            hist.append(s); break
        nl, ns = repair(L, info, lead, lift, T)
        hist.append(dict(s, late=nl, stray=ns))
        if nl + ns == 0:
            break
    res = dict(clip=a.clip, mode=a.mode, base=hist[0], best=best, hist=hist, sec=round(time.time() - t_, 1))
    print(json.dumps(res), flush=True)
    Path(a.out).mkdir(exist_ok=True, parents=True); (Path(a.out) / f"p9_{a.clip}_{a.mode}.json").write_text(json.dumps(res))
