"""DP-predicted move time (anchor distance) vs the IK joint change actually commanded, plan8 'all'. usage: $PY mismatch8.py <clip>..."""
import sys, json, math, numpy as np
from pathlib import Path
sys.path.insert(0, "piano-runner/code/rm75-plan8"); sys.path.insert(1, "piano-runner/code/rm75-plan7"); sys.path.insert(0, "diag")
import plan8 as S8, rm75_env as E
S8.CUT, S8.PROFILE, S8.LAG = 1, "trap", {0: 1, 1: 2, 2: 2, 3: 2, 4: 2}
rows = []
for clip in sys.argv[1:]:
    c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][int(clip)]
    g = E.make_seg_env([c], seed=0); pl = S8.Planner8(g)
    segs_all = {}
    orig = S8.assign_phrase
    def cap(pl_, side, raw):
        n, s = orig(pl_, side, raw); segs_all[side] = s; return n, s
    S8.assign_phrase = cap
    S8.build(pl); S8.assign_phrase = orig
    for side, segs in segs_all.items():
        for a, b in zip(segs, segs[1:]):
            d = abs(b["anchor"] - a["anchor"]); dq = np.abs(b["q"] - a["q"]).max()
            rows.append((d, dq, S8.S.move_steps(d), math.ceil(dq / (S8.VFRAC * E.GymEnv.ARM_STEP)) + 2))
r = np.array(rows); ratio = r[:, 1] / np.maximum(r[:, 0], 1e-3)
print("moves", len(r), "rad per m: median", np.median(ratio[r[:, 0] > 0.01]).round(2), "p90", np.percentile(ratio[r[:, 0] > 0.01], 90).round(2))
print("tiny lateral (<1cm) moves", int((r[:, 0] < 0.01).sum()), "with joint change >0.1 rad:", int(((r[:, 0] < 0.01) & (r[:, 1] > 0.1)).sum()))
print("actual steps > predicted:", int((r[:, 3] > r[:, 2]).sum()), "sum extra steps", int(np.maximum(r[:, 3] - r[:, 2], 0).sum()))
