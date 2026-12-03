# (retry of hd32 with other mirrors) GPU env built from files already on the shared disk: onnxruntime-gpu 1.23.2 + rtmlib from the uv cache, CUDA 12 / cuDNN 9
# libraries from the cu128 torch cache (.uv_cache_c9), found through LD_LIBRARY_PATH. Then smoke test, then G's 2 GPUs.
set -e
G=$W/envhdg2; rm -rf $G
$W/uvbin/uv venv -p $W/uv_python/cpython-3.10-linux-x86_64-gnu/bin/python3 $G
export UV_LINK_MODE=copy UV_CACHE_DIR=$W/.uv_cache_hd UV_HTTP_TIMEOUT=600
inst() {   # try mirrors in turn; already cached wheels are not fetched again
  for IDX in https://pypi.tuna.tsinghua.edu.cn/simple/ https://mirrors.cloud.tencent.com/pypi/simple/ https://pypi.org/simple/ https://mirrors.aliyun.com/pypi/simple/; do
    echo "== $IDX"; timeout 2400 $W/uvbin/uv pip install --python $G/bin/python --index-url $IDX "$@" && return 0
  done; return 1
}
inst onnxruntime-gpu==1.23.2 rtmlib opencv-python-headless
$W/uvbin/uv pip uninstall --python $G/bin/python opencv-python opencv-contrib-python onnxruntime 2>/dev/null || true
inst --reinstall-package opencv-python-headless --reinstall-package onnxruntime-gpu opencv-python-headless onnxruntime-gpu==1.23.2
LIBS=$(ls -d $W/.uv_cache_c9/archive-v0/*/nvidia/*/lib | tr '\n' ':')
echo "export LD_LIBRARY_PATH=$LIBS\${LD_LIBRARY_PATH:-}" > $G/cuda_env.sh; cat $G/cuda_env.sh | cut -c1-300
. $G/cuda_env.sh
ls $W/.uv_cache_c9/archive-v0/*/nvidia/cudnn/lib/ $W/.uv_cache_c9/archive-v0/*/nvidia/cublas/lib/ | head
$G/bin/python -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
CUDA_VISIBLE_DEVICES=0 $G/bin/python -W ignore kp_batch.py $D $W/human/kp_test_g2 --threads 2 --limit 1 --device cuda 2>&1 | tail -6
find $W/human/kp_test_g2 -name "CAM_*.npz" | grep -q npz || { echo "smoke test failed"; exit 1; }
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s env OMP_NUM_THREADS=2 $G/bin/python -W ignore kp_batch.py $D $O --threads 2 --reverse --shard $s --nshard 2 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $OUT/progress.txt; uptime >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 2 --device cuda" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
