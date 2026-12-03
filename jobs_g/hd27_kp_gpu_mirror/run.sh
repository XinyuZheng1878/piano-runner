# GPU env for keypoints from a domestic PyPI mirror (the default index was ~100 KB/s), then keypoints on G's 2 GPUs.
# C8 (hd22) and H (hd23) start as soon as the smoke test below writes into $W/human/kp_test_g.
set -e
sleep 90                                   # let hd15 (killed) stop writing into the env
G=$W/envhdg_g; rm -rf $G
$W/uvbin/uv venv -p $W/uv_python/cpython-3.10-linux-x86_64-gnu/bin/python3 $G
export UV_LINK_MODE=copy UV_CACHE_DIR=$W/.uv_cache_hd UV_HTTP_TIMEOUT=600
PKGS='onnxruntime-gpu[cuda,cudnn]==1.23.2 rtmlib opencv-python-headless'
ok=0
for IDX in https://mirrors.aliyun.com/pypi/simple/ https://pypi.tuna.tsinghua.edu.cn/simple/ https://mirrors.cloud.tencent.com/pypi/simple/; do
  echo "== index $IDX"; date -u
  if timeout 1800 $W/uvbin/uv pip install --python $G/bin/python --index-url $IDX $PKGS; then ok=1; break; fi
done
[ $ok = 1 ] || { echo "all mirrors failed"; exit 1; }
date -u
$W/uvbin/uv pip uninstall --python $G/bin/python opencv-python opencv-contrib-python onnxruntime 2>/dev/null || true
$W/uvbin/uv pip install --python $G/bin/python --index-url $IDX --reinstall-package opencv-python-headless --reinstall-package onnxruntime-gpu opencv-python-headless onnxruntime-gpu
$G/bin/python -c "import onnxruntime as o; o.preload_dlls(); print(o.__version__, o.get_available_providers())"
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
CUDA_VISIBLE_DEVICES=0 $G/bin/python -W ignore kp_batch.py $D $W/human/kp_test_g --threads 4 --limit 1 --device cuda 2>&1 | tail -4
find $W/human/kp_test_g -name "CAM_*.npz" | grep -q npz || { echo "smoke test failed"; exit 1; }
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((s % 2)) env OMP_NUM_THREADS=4 $G/bin/python -W ignore kp_batch.py $D $O --threads 4 --reverse --shard $s --nshard 4 --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -qn 1 $OUT/shard*.log > $OUT/progress.txt; find $O -name "CAM_*.npz" | wc -l >> $OUT/progress.txt; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> $OUT/progress.txt; done ) & P=$!
sleep 30; while pgrep -f "kp_batch.py.*--nshard 4 --device cuda" >/dev/null; do sleep 60; done
kill $P; tail -qn 3 $OUT/shard*.log
