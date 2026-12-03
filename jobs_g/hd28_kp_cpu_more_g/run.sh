# Replaces the hd26 processes on machine g that crashed on a corrupt model download: 3 more CPU processes x 8 threads.
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp
cd $CODE/human-hand/vision
for s in $(seq 0 2); do
  OMP_NUM_THREADS=8 $PY -W ignore kp_batch.py $D $O --device cpu --threads 8 --reverse --shard $s --nshard 3 > $OUT/shard$s.log 2>&1 &
  sleep 20
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; done ) & P=$!
while pgrep -f "kp_batch.py.*--nshard 3" >/dev/null; do sleep 60; done
kill $P; tail -qn 2 $OUT/shard*.log
