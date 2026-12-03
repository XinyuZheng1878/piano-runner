# GPU keypoints on c8 with the env built by hd32 on G (starts once G's smoke test passed). 8 GPUs x 1 process x 2 threads.
G=$W/envhdg2
until find $W/human/kp_test_g2 -name "CAM_*.npz" 2>/dev/null | grep -q npz; do sleep 60; done
. $G/cuda_env.sh
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp
cd $CODE/human-hand/vision
for s in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$s taskset -c $((112+2*s)),$((113+2*s)) env OMP_NUM_THREADS=2 $G/bin/python -W ignore kp_batch.py $D $O --threads 2 --shard $s --nshard 8 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $OUT/progress.txt; uptime >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 8 --device cuda" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
