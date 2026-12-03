# Keypoints on H (2 GPUs, 20 cores), using the env that hd15 installs on G (shared disk).
G=$W/envhdg_g
until find $W/human/kp_test_g -name "CAM_*.npz" 2>/dev/null | grep -q npz; do sleep 60; done
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((s % 2)) env OMP_NUM_THREADS=4 $G/bin/python -W ignore kp_batch.py $D $O --threads 4 --shard $s --nshard 4 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 4 --device" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
