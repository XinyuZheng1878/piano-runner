# D has a ~20-core quota (nproc says 64): 2 processes x 4 threads only. Shares the video list via lock files.
echo "cpu quota: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)"
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp
cd $CODE/human-hand/vision
sleep 90   # hd29's processes stop first; their locks are then taken over (dead pid on this host)
for s in 0 1; do
  OMP_NUM_THREADS=4 $PY -W ignore kp_batch.py $D $O --device cpu --threads 4 --reverse --shard $s --nshard 2 > $OUT/shard$s.log 2>&1 &
  sleep 20
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; uptime >> $OUT/progress.txt; done ) & P=$!
while pgrep -f "kp_batch.py.*--device cpu.*--nshard 2" >/dev/null; do sleep 60; done
kill $P; tail -qn 2 $OUT/shard*.log
