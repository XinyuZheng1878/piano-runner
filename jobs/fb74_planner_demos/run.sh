# Planner demos as extra action-labelled FB experts (main, 2026-12-08): shadow-plan/phrase.py (whole-phrase rule planner, 0.446 on 42 PIG clips)
# recorded with fb/record_planner.py on the FB training pool (eval_clips.json pieces excluded), record_expert format, 2 episodes per clip (clean + noise 0.1);
# a clip is kept only if its clean episode has F1 >= 0.7. 14 single-thread shards (A: 16 cores for planner demos / handdist checks, fb73 uses 2). ~15 s per clip.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$SNAP/shadow-plan:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$W/env2/bin/python; D=$W/experts/planner_v1; mkdir -p $D
for s in $(seq 0 13); do
  $PY -W ignore fb/record_planner.py --clips out/clips.json --exclude-pieces out/eval_clips.json --out $D --shard $s --shards 14 2>&1 | grep -v "fingering reward" > $OUT/shard_$s.log &
done
wait
cat $D/summary_*.tsv | sort -n > $OUT/summary.tsv
awk -F'\t' '{n++; s[$3]++} END{for(k in s) print k, s[k]; print "total", n}' $OUT/summary.tsv
ls $D/*.npz | wc -l; du -sh $D
