# GPU keypoints for the sessions still uploading (1112/1119/1123/1125/1126/1203) on c8 GPUs 3-7 (FB fb40r-42r use 0-2).
# 5 procs x 2 threads = 10 cores pinned 112-121 (hd slot on C8: 16). Skips videos changed in the last 20 min and redoes
# outputs older than their video (made from a partial upload). G/H were reclaimed, so c8 does it alone.
. $W/hdgpu_env.sh
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp
cd $CODE/human-hand/vision
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$((s+3)) taskset -c $((112+2*s)),$((113+2*s)) env OMP_NUM_THREADS=2 $PY -W ignore kp_batch.py $D $O --threads 2 --shard $s --nshard 5 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $OUT/progress.txt; uptime >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 5 --device cuda" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log; find $O -name "CAM_*.npz" | wc -l
for s in 20261112 20261119 20261123 20261125 20261126 20261203; do echo "$s videos $(find $D/$s -name 'CAM_[135].*' | wc -l) kp $(find $O/$s -name 'CAM_*.npz' 2>/dev/null | wc -l) newest_video $(find $D/$s -name 'CAM_*' -printf '%TY-%Tm-%Td_%TH:%TM\n' | sort | tail -1)"; done | tee $OUT/sessions.txt
