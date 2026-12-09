"""press/release timing of plan7-best notes (isolated on their key: no other note on that key within 6 frames).
onset = first sounding frame - t0 ; release = first silent frame after the run - t1 ; per finger
usage: $PY lat7.py <clip> [ideal|real] [press_lag]  -> one json line"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "piano-runner/code/rm75-plan7"); sys.path.insert(0, "diag")
import plan7 as S, diagnose as D, rm75_env as E
S.THUMB, S.ASSIGN, S.MOVE, S.PRESS_LAG, S.WAIT_ARRIVE = 1, "phrase", "liftfit", int(sys.argv[3]) if len(sys.argv) > 3 else 1, 1
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][int(sys.argv[1])]
g = E.make_seg_env([c], seed=0); pl = S.Planner7(g); tgt, info = S.build(pl)
mode = sys.argv[2] if len(sys.argv) > 2 else "ideal"; D.KP_SCALE = 1 if mode == "ideal" else 30
L = D.run(g, pl, tgt, mode); on, want = L["on"], L["want"]; T = len(on)
out = []
for s in ("right", "left"):
    for n in info[s]:
        k, t0, t1 = n["key"], n["t0"], n["t1"]
        if t0 < 7 or t1 + 7 > T or want[t0 - 6:t0, k].any() or want[t1:t1 + 6, k].any():
            continue
        w = on[t0 - 6:t1 + 7, k]; idx = np.where(w)[0]
        if len(idx) == 0:
            out.append(dict(f=n["finger"], on=None, off=None, dur=t1 - t0)); continue
        a = idx[0]; b = a
        while b + 1 < len(w) and w[b + 1]:
            b += 1
        out.append(dict(f=n["finger"], on=int(a) - 6, off=int(b + 1) - 6 - (t1 - t0), dur=t1 - t0))
print(json.dumps(dict(clip=int(sys.argv[1]), mode=mode, notes=out)))
