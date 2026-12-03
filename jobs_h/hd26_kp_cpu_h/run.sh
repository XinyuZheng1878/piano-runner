# CPU keypoints on machine h while the GPU env downloads: 12 processes x 8 threads (shares the video list via lock files).
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
for s in $(seq 0 11); do
  OMP_NUM_THREADS=8 $PY -W ignore kp_batch.py $D $O --device cpu --threads 8  --shard $s --nshard 12 > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--device cpu" >/dev/null; do sleep 60; done
kill $P; tail -qn 2 $OUT/shard*.log
