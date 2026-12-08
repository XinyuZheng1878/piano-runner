# Planner demos at clean F1 >= 0.6 (main, 2026-12-08: next round uses planner >= 0.6 as action-only, --d-exclude): filter of $W/experts/planner_f05 (fb77, >= 0.5),
# keeping a clip if its clean episode has F1 >= 0.6 and only its episodes with F1 >= 0.6 -> $W/experts/planner_f06. Interim set until sim2real's improved phrase.py. 1 core.
PY=$W/env2/bin/python; S=$W/experts/planner_f05; D=$W/experts/planner_f06; rm -rf $D; mkdir -p $D
$PY - "$S" "$D" <<'PYEOF'
import sys, numpy as np, glob, os
src, dst = sys.argv[1:]; kept = eps = 0
for f in sorted(glob.glob(src + "/planner_*.npz")):
    z = np.load(f); f1 = z["f1"]; ep = z["ep"]
    if f1[0] < 0.6: continue          # f1[i] belongs to episode id i; episode 0 is the clean one
    keep = [i for i in range(len(f1)) if f1[i] >= 0.6]; m = np.isin(ep, keep)
    _, new = np.unique(ep[m], return_inverse=True)
    out = {k: z[k][m] for k in ("obs", "next_obs", "ach", "act", "score", "next_score")}
    np.savez_compressed(os.path.join(dst, os.path.basename(f)), **out, ep=new.astype(np.int32), f1=f1[keep], clip=z["clip"])
    kept += 1; eps += len(keep)
print("clips", kept, "episodes", eps)
PYEOF
du -sh $D
