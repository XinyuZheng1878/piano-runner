"""Where plan7 (best variant: thumb + phrase DP + liftfit + press lag + wait-arrive) loses key-frames.
Every missed frame (key wanted, not sounding) and wrong frame (sounding, not wanted) gets one cause.
usage (workspace root): source diag/env.sh; "$PY" piano-runner/code/diag/why7.py --clip 470 --modes ideal,x30 --out diag/out_why7"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rm75-plan7")); sys.path.insert(0, str(HERE.parents[2] / "diag"))
import plan7 as S, diagnose as D, rm75_env as E

ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--modes", default="ideal,x30")
ap.add_argument("--out", default="diag/out_why7"); ap.add_argument("--plan8", type=int, default=0); a = ap.parse_args()
S.THUMB, S.ASSIGN, S.MOVE, S.PRESS_LAG, S.WAIT_ARRIVE = 1, "phrase", "liftfit", 1, 1
if a.plan8:  # plan8 best (all_c01)
    sys.path.insert(0, str(HERE.parent / "rm75-plan8")); import plan8 as S8
    S8.CUT, S8.PROFILE, S8.LAG = 1, "trap", {0: 1, 1: 2, 2: 2, 3: 2, 4: 2}; S.F.CONT_W = 0.01
    S.build = S8.build; S.PRESS_LAG = 1
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = S.Planner7(g); tgt, info = S.build(pl)
PRESS_LAG = max(S8.LAG.values()) if a.plan8 else S.PRESS_LAG
T = len(tgt); K = len(pl.key_y)
# who should play each wanted (t, key): note record + side
owner = {}
for s in ("right", "left"):
    for n in info[s]:
        for t in range(n["t0"], n["t1"]):
            owner[(t, n["key"])] = (s, n, True)
    for n in info[s + "_dropped"]:
        for t in range(n["t0"], n["t1"]):
            owner.setdefault((t, n["key"]), (s, n, False))
mv = {}
for s in ("right", "left"):
    ao = S.Q.SIDE[s][0]
    mv[s] = np.r_[False, np.abs(np.diff(tgt[:, ao:ao + 7], axis=0)).max(1) > 1e-4]
res = dict(clip=a.clip, nps=c.get("notes_per_s"))
for m in a.modes.split(","):
    D.KP_SCALE = 30 if m == "x30" else 1
    L = D.run(g, pl, tgt, "ideal" if m == "ideal" else "real")
    on, want, tips, depth = L["on"], L["want"], L["tips"], L["depth"]
    n_ = min(len(on), T)
    fn, fp = {}, {}
    tp = int((on[:n_] & want[:n_]).sum())
    for t, k in zip(*np.where(want[:n_] & ~on[:n_])):
        o = owner.get((t, k))
        if o is None:
            cz = "no_owner"
        else:
            s, n, ok = o
            si = 0 if s == "right" else 1
            if not ok:
                cz = "dropped(no finger)"
            elif t < n["t0"] + PRESS_LAG + 1:
                cz = "onset(first frames)"
            elif t >= n["t1"] - S.Q.RELEASE_EARLY:
                cz = "release_early"
            elif mv[s][t]:
                cz = "arm_moving(late/held across move)"
            else:
                tip = tips[t][si, n["finger"]]
                dy = abs(tip[1] - pl.key_y[k])
                cz = "finger_off_key(>7mm)" if dy > 0.007 else ("shallow(on key, not deep)" if depth[t][k] > 0.02 else "not_down(on key, no depth)")
        fn[cz] = fn.get(cz, 0) + 1
    for t, k in zip(*np.where(on[:n_] & ~want[:n_])):
        if t > 0 and want[t - 1, k]:
            cz = "late_release"
        elif t + 1 < n_ and want[t + 1, k]:
            cz = "early_press(1 frame)"
        else:
            # nearest fingertip that is at or below key top
            d = np.abs(tips[t][:, :, 1] - pl.key_y[k]) + 1e3 * (tips[t][:, :, 2] > pl.key_top[k] + 0.01)
            si, f = np.unravel_index(np.argmin(d), d.shape); s = ("right", "left")[si]
            act = [n for n in info[s] if n["finger"] == f and n["t0"] <= t < n["t1"]]
            nb = abs(pl.key_y[k] - pl.key_y[act[0]["key"]]) if act else None
            role = ("holding_neighbour" if nb is not None and nb < 0.03 else "holding_far") if act else "idle_finger"
            cz = ("moving_" if mv[s][t] else "still_") + role
        fp[cz] = fp.get(cz, 0) + 1
    res[m] = dict(tp=tp, fn=fn, fp=fp, f1=round(2 * tp / max(2 * tp + sum(fn.values()) + sum(fp.values()), 1), 4))
print(json.dumps(res), flush=True)
Path(a.out).mkdir(exist_ok=True, parents=True); (Path(a.out) / f"w_{a.clip}.json").write_text(json.dumps(res))
