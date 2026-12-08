"""plan5 'fixed' + SKIP: notes whose planned fingertip is not over the key at any step of the note (arm can't get there
in time) are not pressed. Scored with arm kp x1, x30 and ideal arm. usage: $PY diag/skip.py --clip 470"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piano-runner/code/rm75-plan5"))
import diagnose as D, rm75_env as E, plan5 as F, plan as P
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = F.Planner5(g)
hw = pl.ph.bind(pl.task.piano._key_geoms).size[:, 1]
orig = F._write_presses
skipped = [0]

def wp(tgt, ho, presses, hs):
    side = "right" if ho == P.SIDE["right"][1] else "left"
    keep = []
    for n, s in presses:
        reach = any(abs(D.fk_tip(pl, side, tgt[t], n["finger"])[1] - pl.key_y[n["key"]]) <= hw[n["key"]]
                    for t in range(n["t0"], min(n["t1"], len(tgt))))
        if reach: keep.append((n, s))
        else: skipped[0] += 1
    orig(tgt, ho, keep, hs)
F._write_presses = wp
tgt, info = F.build(pl)
r = dict(clip=a.clip, nps=c.get("notes_per_s"), skipped=skipped[0])
for name, kp, mode in (("x1", 1, "real"), ("x30", 30, "real"), ("ideal", 1, "ideal")):
    D.KP_SCALE = kp
    L = D.run(g, pl, tgt, mode)
    on, want = L["on"], L["want"]
    tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
    r[name] = dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)
print(json.dumps(r), flush=True)
