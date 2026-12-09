# Planner demos from the new Shadow planner phrase3:Phrase3 (f8d288ca; main 2026-12-09), default config. Same clips/eval exclusion/recorder as fb77 (record at clean F1 >= 0.5
# -> $W/experts/planner3_f05) and the same >= 0.6 filter as fb78 -> $W/experts/planner_f07 (action-only candidate). Then handdist of sac / planner_f06 / planner_f07.
# Data only: no FB run uses it before the 15M read. 14 single-thread shards on A's spare cores.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$SNAP/shadow-plan:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$W/env2/bin/python; D=$W/experts/planner3_f05; F=$W/experts/planner_f07; mkdir -p $D
for s in $(seq 0 13); do
  $PY -W ignore fb/record_planner.py --planner phrase3:Phrase3 --clips out/clips.json --exclude-pieces out/eval_clips.json --out $D --shard $s --shards 14 --min-f1 0.5 2>&1 | grep -v "fingering reward" > $OUT/shard_$s.log &
done
wait
cat $D/summary_*.tsv | sort -n > $OUT/summary.tsv
awk -F'\t' '{n++; s[$3]++} END{for(k in s) print k, s[k]; print "total", n}' $OUT/summary.tsv
awk -F'\t' '$3!="error"{split($4,f,","); n++; m+=f[1]; for(t=5;t<=8;t++) if(f[1]>=t/10) c[t]++} END{printf "clean F1 mean %.3f over %d clips; >=0.5 %d  >=0.6 %d  >=0.7 %d  >=0.8 %d\n", m/n, n, c[5], c[6], c[7], c[8]}' $OUT/summary.tsv | tee $OUT/counts.txt
rm -rf $F; mkdir -p $F
$PY - "$D" "$F" <<'PYEOF' | tee -a $OUT/counts.txt
import sys, numpy as np, glob, os
src, dst = sys.argv[1:]; kept = eps = fr = 0
for f in sorted(glob.glob(src + "/planner_*.npz")):
    z = np.load(f); f1 = z["f1"]; ep = z["ep"]
    if f1[0] < 0.6: continue
    keep = [i for i in range(len(f1)) if f1[i] >= 0.6]; m = np.isin(ep, keep)
    _, new = np.unique(ep[m], return_inverse=True)
    out = {k: z[k][m] for k in ("obs", "next_obs", "ach", "act", "score", "next_score")}
    np.savez_compressed(os.path.join(dst, os.path.basename(f)), **out, ep=new.astype(np.int32), f1=f1[keep], clip=z["clip"])
    kept += 1; eps += len(keep); fr += int(m.sum())
print("planner_f07 (>= 0.6): clips", kept, "episodes", eps, "frames", fr)
PYEOF
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
$PY -W ignore -c "import torch; torch.set_num_threads(2); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/handdist.py experts --ref $W/handlike/handdist_ref_v2.npz --out $OUT/handdist_experts.json \
  --group sac=$W/experts/e12 --group planner_f06=$W/experts/planner_f06 --group planner_f07=$W/experts/planner_f07 2>&1 | grep -v "fingering reward" | tail -40
