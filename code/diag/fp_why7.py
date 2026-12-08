# where do wrong key-frames come from (x30)? usage: $PY fp_why7.py <clip> phrase|p2 [real|ideal]  (run from the workspace root)
import sys, json, numpy as np
sys.path.insert(0, "piano-runner/code/rm75-plan7"); sys.path.insert(0, "diag")
import plan7 as S, diagnose as D, rm75_env as E
from pathlib import Path
clip = int(sys.argv[1]); S.THUMB, S.ASSIGN, S.MOVE = 1, sys.argv[2], "base"
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][clip]
g = E.make_seg_env([c], seed=0); pl = S.Planner7(g); tgt, info = S.build(pl)
D.KP_SCALE = 30; L = D.run(g, pl, tgt, sys.argv[3] if len(sys.argv) > 3 else "real"); on, want, tips = L["on"], L["want"], L["tips"]
mv = np.r_[False, np.abs(np.diff(tgt[:, S.F.ARM], axis=0)).max(1) > 1e-4]
kx = pl.key_y; cause = {}
for t, k in zip(*np.where(on & ~want)):
    if t > 0 and want[t - 1, k]: c_ = "late_release"
    else:
        d = np.abs(tips[t][:, :, 1] - kx[k]); s, f = np.unravel_index(np.argmin(d + 1e3 * (tips[t][:, :, 2] > pl.key_top[k] + 0.01)), d.shape)
        side = ["right", "left"][s]
        mine = [n for n in info[side] if n["finger"] == f and n["t0"] - 2 <= t < n["t1"]]
        role = "pressing" if any(n["t0"] <= t < n["t1"] for n in mine) else ("about_to_press" if mine else "idle")
        same = any(n["key"] == k for n in mine)
        if role == "idle":
            role = f"idle_{S.Q.FINGERS[f]}_dz{int(1000*(tips[t][s, f, 2]-pl.key_top[k]))//5*5}_nextnote{min([n['t0']-t for n in info[side] if n['t0']>t] or [99])}"[:60]
        c_ = ("moving_" if t < len(mv) and mv[t] else "still_") + role + (("_samekey" if same else "_otherkey") if role != "idle" else "") + f"_d{1000*abs(tips[t][s, f, 1]-kx[k]):.0f}"[:3]
    c_ = c_.rsplit("_d",1)[0]; cause[c_] = cause.get(c_, 0) + 1
print(clip, sys.argv[2], sorted(cause.items(), key=lambda x: -x[1]))
