"""Score plan7 variants on one clip: arm kp x1 / x30 / ideal (perfect arm). Per variant: F1, tp/fp/fn, wrong-press
frames while the arm moves, notes, dropped, shifts (windows - 1), late moves, IK error.
usage: source diag/env.sh; "$PY" piano-runner/code/rm75-plan7/eval7.py --clip 470 --variants base,thumb --out diag/out_p7"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "diag")); sys.path.insert(1, str(HERE.parent / "diag"))
import plan7 as S, diagnose as D, rm75_env as E, plan as P

VARIANTS = {  # name: THUMB, ASSIGN, MOVE
    "base": (0, "p2", "base"), "thumb": (1, "p2", "base"), "phrase_nothumb": (0, "phrase", "base"),
    "phrase": (1, "phrase", "base"), "phrase_lift": (1, "phrase", "lift"), "lift": (0, "p2", "lift"),
    "phrase_liftfit": (1, "phrase", "liftfit")}
# extra variants: name + "+lag" (P7_PRESS_LAG=1), "+arrive" (P7_WAIT_ARRIVE=1), combinable: phrase+lag+arrive
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--variants", default="base,thumb")
ap.add_argument("--out", default="diag/out_p7"); ap.add_argument("--modes", default="x1,x30,ideal")
a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0)
res = dict(clip=a.clip, nps=c.get("notes_per_s"))
pls = {}
for v in a.variants.split(","):
    t_ = time.time()
    S.THUMB, S.ASSIGN, S.MOVE = VARIANTS[v.split("+")[0]]
    S.PRESS_LAG = int("lag" in v.split("+")); S.WAIT_ARRIVE = int("arrive" in v.split("+"))
    if S.THUMB not in pls:
        pls[S.THUMB] = S.Planner7(g)
    pl = pls[S.THUMB]
    tgt, info = S.build(pl)
    r = dict(notes=sum(len(info[s]) + len(info[s + "_dropped"]) for s in ("right", "left")),
             dropped=sum(len(info[s + "_dropped"]) for s in ("right", "left")),
             thumb_notes=sum(1 for s in ("right", "left") for n in info[s] if n["finger"] == 0),
             shifts=sum(max(info[s + "_segments"] - 1, 0) for s in ("right", "left")),
             late_moves=sum(info[s + "_infeasible_moves"] for s in ("right", "left")),
             late_steps=sum(info[s + "_late_steps"] for s in ("right", "left")),
             ik_err_p90_mm=round(1000 * float(np.percentile([n["ik_err"] for s in ("right", "left") for n in info[s]] or [0], 90)), 1))
    mv = np.r_[False, np.abs(np.diff(tgt[:, S.F.ARM], axis=0)).max(1) > 1e-4]
    for m in a.modes.split(","):
        D.KP_SCALE = 30 if m == "x30" else 1
        L = D.run(g, pl, tgt, "ideal" if m == "ideal" else "real")
        on, want = L["on"], L["want"]; n = min(len(on), len(mv))
        tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
        fpm = int((on[:n] & ~want[:n])[mv[:n]].sum())
        r[m] = dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn, fp_moving=fpm)
    r["sec"] = round(time.time() - t_, 1)
    res[v] = r
print(json.dumps(res), flush=True)
Path(a.out).mkdir(exist_ok=True); (Path(a.out) / f"p7_{a.clip}_{a.variants.replace(',', '_')}.json").write_text(json.dumps(res))
