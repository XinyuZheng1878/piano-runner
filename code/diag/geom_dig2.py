"""plan5 'fixed': classify notes whose planned fingertip is never over its key during the note.
late_arm: the planned fingertip gets over the key within 20 steps after the note ends (arm arrives too late);
arm_moving: arm command changes during the whole note and never reaches the key; static_off: arm still, still off."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piano-runner/code/rm75-plan5"))
import diagnose as D, rm75_env as E, plan5 as F
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = F.Planner5(g)
hw = pl.ph.bind(pl.task.piano._key_geoms).size[:, 1]
tgt, info = F.build(pl)
r = dict(clip=a.clip, nps=c.get("notes_per_s"), ok=0, late_arm=0, arm_moving=0, static_off=0, dur_bad=[], dur_ok=[], dropped=len(info["right_dropped"]) + len(info["left_dropped"]), static_dy=[])
for side in ("right", "left"):
    ao = D.P.SIDE[side][0]
    for n in info[side]:
        on = lambda t: abs(D.fk_tip(pl, side, tgt[t], n["finger"])[1] - pl.key_y[n["key"]]) <= hw[n["key"]]
        w = range(n["t0"], min(n["t1"], len(tgt)))
        if any(on(t) for t in w):
            r["ok"] += 1; r["dur_ok"].append(n["t1"] - n["t0"]); continue
        r["dur_bad"].append(n["t1"] - n["t0"])
        if any(on(t) for t in range(min(n["t1"], len(tgt)), min(n["t1"] + 20, len(tgt)))):
            r["late_arm"] += 1
        elif np.abs(np.diff(tgt[n["t0"]:max(n["t1"], n["t0"] + 2), ao:ao + 7], axis=0)).max() > 1e-4:
            r["arm_moving"] += 1
        else:
            r["static_off"] += 1; r["static_dy"].append(abs(D.fk_tip(pl, side, tgt[n["t0"]], n["finger"])[1] - pl.key_y[n["key"]]) * 1000)
for k in ("dur_bad", "dur_ok", "static_dy"):
    r[k] = float(np.median(r[k])) if r[k] else None
print(json.dumps(r), flush=True)
