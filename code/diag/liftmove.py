"""plan5 'fixed' variants, scored with arm kp x1 / x30 / ideal:
  lift : every playing finger lifted (IDLE_MCP) on steps where the arm command moves (held notes end when the arm leaves)
  lift_skip : lift + notes the arm can't reach in time are not pressed
usage: $PY diag/liftmove.py --clip 470"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piano-runner/code/rm75-plan5"))
import diagnose as D, rm75_env as E, plan5 as F, plan as P, plan2 as Q
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = F.Planner5(g)
hw = pl.ph.bind(pl.task.piano._key_geoms).size[:, 1]
orig = F._write_presses

def lift(tgt):
    out = tgt.copy()
    for side in ("right", "left"):
        ao, ho = P.SIDE[side]
        mv = np.r_[False, np.abs(np.diff(tgt[:, ao:ao + 7], axis=0)).max(1) > 1e-4]
        for f in Q.PLAY:
            out[mv, ho + Q.CH[f][1]] = Q.IDLE_MCP
    return np.clip(out, pl.lo, pl.hi)

def wp_skip(tgt, ho, presses, hs):
    side = "right" if ho == P.SIDE["right"][1] else "left"
    orig(tgt, ho, [(n, s) for n, s in presses if any(abs(D.fk_tip(pl, side, tgt[t], n["finger"])[1] - pl.key_y[n["key"]]) <= hw[n["key"]]
                                                       for t in range(n["t0"], min(n["t1"], len(tgt))))], hs)
base, _ = F.build(pl)
F._write_presses = wp_skip; skp, _ = F.build(pl); F._write_presses = orig
r = dict(clip=a.clip, nps=c.get("notes_per_s"))
for vname, tgt in (("lift", lift(base)), ("lift_skip", lift(skp))):
    for name, kp, mode in (("x1", 1, "real"), ("x30", 30, "real"), ("ideal", 1, "ideal")):
        D.KP_SCALE = kp
        L = D.run(g, pl, tgt, mode); on, want = L["on"], L["want"]
        tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
        r[f"{vname}_{name}"] = dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)
print(json.dumps(r), flush=True)
