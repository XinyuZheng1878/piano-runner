# Planner demos, looser filter: clean-episode F1 >= 0.5 (fb74 at >= 0.7 kept only 11 of 374 clips / 7 pieces; >= 0.5 is 133 clips). Same recorder, separate dir $W/experts/planner_f05; the next round picks one. (fb76 was an empty script.)
# 14 single-thread shards on A (planner-demo slot; fb74 finished; fb75 uses 2 -> 16).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$SNAP/shadow-plan:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$W/env2/bin/python; D=$W/experts/planner_f05; mkdir -p $D
for s in $(seq 0 13); do
  $PY -W ignore fb/record_planner.py --clips out/clips.json --exclude-pieces out/eval_clips.json --out $D --shard $s --shards 14 --min-f1 0.5 2>&1 | grep -v "fingering reward" > $OUT/shard_$s.log &
done
wait
cat $D/summary_*.tsv | sort -n > $OUT/summary.tsv
awk -F'\t' '{n++; s[$3]++} END{for(k in s) print k, s[k]; print "total", n}' $OUT/summary.tsv
ls $D/*.npz | wc -l; du -sh $D
