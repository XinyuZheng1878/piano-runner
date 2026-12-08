"""42-clip ladder for plan5: one process per clip, variants share the planner (IK cache).
usage: "$PY" ladder.py --clip 470 --out diag/out_p5"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan5 as F
import plan as P
import rm75_env as E

VARIANTS = [  # name, CONT, FEAS, HOLD, FF, FF_CONTACT
    ("cont", 1, 0, 0, 0, 0), ("cont_feas", 1, 1, 0, 0, 0), ("fixed", 1, 1, 1, 0, 0),
    ("fixed_ff_free", 1, 1, 1, 1, 0), ("fixed_ff_contact", 1, 1, 1, 1, 1)]

ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--out", default="diag/out_p5")
a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0)
pl = F.Planner5(g)
res = dict(clip=a.clip, notes_per_s=c.get("notes_per_s"))
for name, cont, feas, hold, ff, ffc in VARIANTS:
    F.CONT, F.FEAS, F.HOLD = cont, feas, hold
    if not ff:
        tgt, info = F.build(pl)
        base = tgt
        d = np.abs(np.diff(tgt[10:, F.ARM], axis=0))
        r = dict(f1=P.score(g, tgt)[0], viol=int((d > g.ARM_STEP + 1e-9).sum()),
                 infeasible=info.get("right_infeasible_moves", 0) + info.get("left_infeasible_moves", 0))
        if name == "fixed":
            r["f1_arm_ideal"] = F.score_arm_ideal(g, tgt)[0]
            np.savez(Path(a.out) / f"t{a.clip}_fixed.npz", targets=tgt)
    else:
        t2, hist = F.feedforward(g, base, bool(ffc))
        r = dict(f1=P.score(g, t2)[0], track=[round(x, 4) for x in hist])
    res[name] = r
print(json.dumps(res), flush=True)
(Path(a.out) / f"p5_{a.clip}.json").write_text(json.dumps(res))
