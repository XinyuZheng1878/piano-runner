"""Score plan8 variants on one clip (x1 / x30 / ideal). A variant is a set of env-style overrides, e.g.
  base            (= plan7 best)
  cut             CUT=1
  lag2            fingers 1-4 press lag 2, thumb 1
usage (workspace root): source diag/env.sh; "$PY" piano-runner/code/rm75-plan8/eval8.py --clip 470 --variants base,cut --out diag/out_p8"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "rm75-plan7")); sys.path.insert(0, str(HERE.parents[2] / "diag"))
import os
import plan8 as S8, diagnose as D, rm75_env as E
if os.environ.get("P8_THUMB_SWAP") == "1":  # thumb channels 5/10 swapped (joint0 <- ch5, joint1 <- ch10), as the MJCF ranges suggest
    from robopianist.models.hands import rm75_l20_mapping as _M
    _M.JOINT_MAP[0], _M.JOINT_MAP[1] = 5, 10
    S8.S.THUMB_POSE.update({"right": {5: 51, 0: 204, 11: 230, 10: 204}, "left": {5: 26, 0: 204, 11: 255, 10: 204}})

def lag(v):
    return {f: (int(v[0]) if f == 0 else int(v[1])) for f in range(5)}

VARIANTS = {
    "base": {}, "cut": dict(CUT=1), "lag12": dict(LAG=lag("12")), "lag13": dict(LAG=lag("13")), "lag22": dict(LAG=lag("22")),
    "trap": dict(PROFILE="trap"), "cut_lag12": dict(CUT=1, LAG=lag("12")), "cut_trap": dict(CUT=1, PROFILE="trap"),
    "all_rf": dict(CUT=1, PROFILE="trap", RAMPFIX=1, LAG=lag("11")),
    "all_rf_rel2": dict(CUT=1, PROFILE="trap", RAMPFIX=1, LAG=lag("11"), REL=2),
    "all_rf_rel3": dict(CUT=1, PROFILE="trap", RAMPFIX=1, LAG=lag("11"), REL=3),
    "all_rf_l12": dict(CUT=1, PROFILE="trap", RAMPFIX=1, LAG=lag("12"), REL=2),
    "all_rf_l01": dict(CUT=1, PROFILE="trap", RAMPFIX=1, LAG=lag("01"), REL=2),
    "all_c02": dict(CUT=1, LAG=lag("12"), PROFILE="trap", CONT_W=0.02),
    "all_c05": dict(CUT=1, LAG=lag("12"), PROFILE="trap", CONT_W=0.05),
    "all_c05_r5": dict(CUT=1, LAG=lag("12"), PROFILE="trap", CONT_W=0.05, RAD_PER_M=5.0),
    "all_c10": dict(CUT=1, LAG=lag("12"), PROFILE="trap", CONT_W=0.1),
    "all_c01": dict(CUT=1, LAG=lag("12"), PROFILE="trap", CONT_W=0.01),
    "all_c005": dict(CUT=1, LAG=lag("12"), PROFILE="trap", CONT_W=0.005),
    "c02_only": dict(CONT_W=0.02),
    "all_r5": dict(CUT=1, LAG=lag("12"), PROFILE="trap", RAD_PER_M=5.0),
    "all": dict(CUT=1, LAG=lag("12"), PROFILE="trap"), "all13": dict(CUT=1, LAG=lag("13"), PROFILE="trap"),
}
DEF = dict(RAMPFIX=S8.RAMPFIX, REL=S8.REL, ARRIVE_PRESS=S8.ARRIVE_PRESS, CUT=S8.CUT, LAG=dict(S8.LAG), PROFILE=S8.PROFILE, CUT_DY=S8.CUT_DY, VFRAC=S8.VFRAC)
CONT_W0, RPM0 = S8.S.F.CONT_W, S8.S.RAD_PER_M
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--variants", default="base")
ap.add_argument("--out", default="diag/out_p8"); ap.add_argument("--modes", default="x1,x30,ideal")
a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = S8.Planner8(g)
res = dict(clip=a.clip, nps=c.get("notes_per_s"))
for v in a.variants.split(","):
    t_ = time.time()
    cw = VARIANTS[v].get("CONT_W", CONT_W0)
    if S8.S.F.CONT_W != cw:
        S8.S.F.CONT_W = cw; pl._ik_cache.clear()
    S8.S.RAD_PER_M = VARIANTS[v].get("RAD_PER_M", RPM0)
    for k, x in {**DEF, **VARIANTS[v]}.items():
        if k not in ("CONT_W", "RAD_PER_M"):
            setattr(S8, k, x)
    tgt, info = S8.build(pl)
    r = dict(notes=sum(len(info[s]) + len(info[s + "_dropped"]) for s in ("right", "left")),
             dropped=sum(len(info[s + "_dropped"]) for s in ("right", "left")),
             shifts=sum(max(info[s + "_segments"] - 1, 0) for s in ("right", "left")),
             late_moves=sum(info[s + "_infeasible_moves"] for s in ("right", "left")),
             late_steps=sum(info[s + "_late_steps"] for s in ("right", "left")),
             cut=sum(info.get(s + "_cut", 0) for s in ("right", "left")))
    for m in a.modes.split(","):
        D.KP_SCALE = 30 if m == "x30" else 1
        L = D.run(g, pl, tgt, "ideal" if m == "ideal" else "real")
        on, want = L["on"], L["want"]
        tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
        r[m] = dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)
    r["sec"] = round(time.time() - t_, 1)
    res[v] = r
print(json.dumps(res), flush=True)
Path(a.out).mkdir(exist_ok=True, parents=True); (Path(a.out) / f"p8_{a.clip}_{a.variants.replace(',', '_')}.json").write_text(json.dumps(res))
