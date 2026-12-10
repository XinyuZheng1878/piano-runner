# Pure-planner arm of the 3-way comparison on the FB held-out set: phrase3:Phrase3 (default cfg) and phrase:PhrasePlanner, one clean episode on each of the 40 unseen
# eval segments (out/eval_clips.json; their pieces are excluded from FB training and from all planner demos). Same env/F1 as FB eval (seg_env, FB WEIGHTS, finger_ahead;
# tp/fp/fn over key-frames). Recordings go to a scratch dir and are never used as demos. 14 single-thread shards on A (planner/handdist slot).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$SNAP/shadow-plan:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$W/env2/bin/python
for P in phrase3:Phrase3 phrase:PhrasePlanner; do
  D=$W/scratch_eval/$JOB/${P%%:*}; rm -rf $D; mkdir -p $D
  for s in $(seq 0 13); do
    $PY -W ignore fb/record_planner.py --planner $P --clips out/eval_clips.json --out $D --shard $s --shards 14 --episodes 1 --min-f1 0 2>&1 | grep -v "fingering reward" > $OUT/${P%%:*}_shard_$s.log &
  done
  wait
  cat $D/summary_*.tsv | sort -n > $OUT/eval40_${P%%:*}.tsv
  awk -F'\t' -v p=$P '$3!="error"{split($4,f,","); n++; m+=f[1]} $3=="error"{e++} END{printf "%s: mean F1 %.4f over %d unseen segments, %d errors\n", p, m/n, n, e}' $OUT/eval40_${P%%:*}.tsv
done
