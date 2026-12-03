# CPU keypoints on B, from the end of the list (the C8 GPU job starts from the front; finished videos are skipped).
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
for s in 0 1 2 3 4 5 6 7; do
  $PY -W ignore kp_batch.py $D $O --device cpu --threads 6 --reverse --shard $s --nshard 8 > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 300; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "*.npz" | wc -l >> $OUT/progress.txt; done ) & P=$!
while pgrep -f "kp_batch.py.*--reverse" >/dev/null; do sleep 60; done; kill $P
tail -qn 2 $OUT/shard*.log
