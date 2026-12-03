# While C8 (GPU) is down: 2D keypoints on B's CPUs, 8 processes x 6 threads, from the end of the list (the GPU job
# starts from the front; finished videos are skipped by both).
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
for s in 0 1 2 3 4 5 6 7; do
  OMP_NUM_THREADS=6 $PY -W ignore kp_batch.py $D $O --device cpu --threads 6 --reverse --shard $s --nshard 8 > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 300; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "*.npz" | wc -l >> $OUT/progress.txt; done ) &
wait
