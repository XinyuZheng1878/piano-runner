# Keypoints on C8 (8 GPUs, pinned to cores 112-127 next to the FB runs), using the env that hd15 installs on G (shared disk).
G=$W/envhdg_g
until find $W/human/kp_test_g -name "CAM_*.npz" 2>/dev/null | grep -q npz; do sleep 60; done   # G's install + smoke test passed
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
NS=8
for s in $(seq 0 $((NS-1))); do
  CUDA_VISIBLE_DEVICES=$s taskset -c $((112+2*s)),$((113+2*s)) env OMP_NUM_THREADS=2 $G/bin/python -W ignore kp_batch.py $D $O --threads 2 --shard $s --nshard $NS --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard $NS" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
