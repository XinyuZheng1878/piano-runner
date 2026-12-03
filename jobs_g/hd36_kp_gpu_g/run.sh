# GPU keypoints without any download: the CPU env envhd (rtmlib, opencv, numpy) + the GPU build of onnxruntime 1.23.2
# copied from the uv cache (already fully unpacked there) in front on PYTHONPATH + CUDA 12 / cuDNN 9 libs from .uv_cache_c9.
set -e
A=$(dirname $(ls -d $W/.uv_cache_hd/archive-v0/*/onnxruntime_gpu-1.23.2.dist-info | head -1)); echo "ort-gpu archive: $A"; ls $A
rm -rf $W/ortgpu; mkdir -p $W/ortgpu; cp -r $A/onnxruntime $A/onnxruntime_gpu-1.23.2.dist-info $W/ortgpu/
LIBS=$(ls -d $W/.uv_cache_c9/archive-v0/*/nvidia/*/lib | tr '\n' ':')
cat > $W/hdgpu_env.sh <<EOT
export PY=$W/envhd/bin/python
export PYTHONPATH=$W/ortgpu\${PYTHONPATH:+:\$PYTHONPATH}
export LD_LIBRARY_PATH=$LIBS\${LD_LIBRARY_PATH:-}
EOT
. $W/hdgpu_env.sh
$PY -c "import onnxruntime as o; print(o.__file__, o.__version__, o.get_available_providers())"
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
rm -rf $W/human/kp_test_g3
CUDA_VISIBLE_DEVICES=0 $PY -W ignore kp_batch.py $D $W/human/kp_test_g3 --threads 2 --limit 1 --device cuda 2>&1 | tail -6
find $W/human/kp_test_g3 -name "CAM_*.npz" | grep -q npz || { echo "smoke test failed"; exit 1; }
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s env OMP_NUM_THREADS=2 $PY -W ignore kp_batch.py $D $O --threads 2 --reverse --shard $s --nshard 2 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $OUT/progress.txt; uptime >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 2 --device cuda" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
