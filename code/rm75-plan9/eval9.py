"""plan9 = plan8 best (all_c01) with the hand-window DP also charging for held notes a move cuts short (w_cut).
usage (workspace root): source diag/env.sh; "$PY" piano-runner/code/rm75-plan9/eval9.py --clip 54 --wcut 0,0.5,2 --out diag/out_p9"""
import argparse, functools, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "rm75-plan8")); sys.path.insert(2, str(HERE.parent / "rm75-plan7")); sys.path.insert(0, str(HERE.parents[2] / "diag"))
import phrase_dp9, plan8 as S8, diagnose as D, rm75_env as E, repair9 as R

ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--wcut", default="0")
ap.add_argument("--modes", default="x1,x30"); ap.add_argument("--out", default="diag/out_p9")
a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = S8.Planner8(g); R.setup_best(pl)
res = dict(clip=a.clip)
for w in a.wcut.split(","):
    t_ = time.time()
    shim = type(sys)("phrase_dp"); shim.plan = functools.partial(phrase_dp9.plan, w_cut=float(w)); sys.modules["phrase_dp"] = shim
    tgt, info = S8.build(pl)
    r = dict(segments=sum(info[s + "_segments"] for s in R.SIDES), dropped=sum(len(info[s + "_dropped"]) for s in R.SIDES),
             cut=sum(info.get(s + "_cut", 0) for s in R.SIDES), late_steps=sum(info[s + "_late_steps"] for s in R.SIDES))
    for m in a.modes.split(","):
        D.KP_SCALE = 30 if m == "x30" else 1
        r[m] = R.score(D.run(g, pl, tgt, "ideal" if m == "ideal" else "real"))
    r["sec"] = round(time.time() - t_, 1); res["w" + w] = r
print(json.dumps(res), flush=True)
Path(a.out).mkdir(exist_ok=True, parents=True); (Path(a.out) / f"p9_{a.clip}.json").write_text(json.dumps(res))
