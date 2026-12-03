# H (~20-core quota, FB runs here too): GPU keypoints only, 1 process per GPU x 2 threads, env installed by hd30 on G.
echo "cpu quota: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)  nproc $(nproc)"
G=$W/envhdg_g
sleep 120; until find $W/human/kp_test_g -name "CAM_*.npz" 2>/dev/null | grep -q npz; do sleep 60; done
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp
cd $CODE/human-hand/vision
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s env OMP_NUM_THREADS=2 $G/bin/python -W ignore kp_batch.py $D $O --threads 2 --shard $s --nshard 2 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $OUT/progress.txt; uptime >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 2 --device cuda" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
