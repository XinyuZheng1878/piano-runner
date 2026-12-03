# 2D hand keypoints for all takes (calibrated cams) on the C8 GPUs, sharing them with the FB runs (moderate CPU).
set -e
G=$W/envhdg; PYG=$(cat $W/.gpu_py_c8); rm -f $G/lib/python3.10/site-packages/zz_gpu.pth
if true; then
  [ -x $G/bin/python ] || $W/uvbin/uv venv -p $W/uv_python/cpython-3.10-linux-x86_64-gnu/bin/python3 $G

  UV_LINK_MODE=copy $W/uvbin/uv pip install --python $G/bin/python "onnxruntime-gpu[cuda,cudnn]==1.23.2" rtmlib opencv-python-headless
  UV_LINK_MODE=copy $W/uvbin/uv pip uninstall --python $G/bin/python opencv-python opencv-contrib-python onnxruntime 2>/dev/null || true
  UV_LINK_MODE=copy $W/uvbin/uv pip install --python $G/bin/python --reinstall-package opencv-python-headless --reinstall-package onnxruntime-gpu opencv-python-headless onnxruntime-gpu
fi
$G/bin/python -c "import onnxruntime as o; o.preload_dlls() if hasattr(o,'preload_dlls') else None; print(o.__version__, o.get_available_providers())"
$G/bin/python -c "from rtmlib import Wholebody; Wholebody(mode='performance', backend='onnxruntime', device='cpu')" 2>&1 | tail -1
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; O=$W/human/kp; mkdir -p $O
cd $CODE/human-hand/vision
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
# smoke test: one video on GPU 0 must work before the batch starts
CUDA_VISIBLE_DEVICES=0 taskset -c 112,113 $G/bin/python -W ignore kp_batch.py $D $W/human/kp_test --threads 2 --limit 1 --device cuda 2>&1 | tail -5
ls $W/human/kp_test/*/*/*.npz $W/human/kp_test/*/*/*/*.npz 2>/dev/null | head -2 | grep -q npz || { echo "smoke test failed"; exit 1; }
NS=8
for s in $(seq 0 $((NS-1))); do
  CUDA_VISIBLE_DEVICES=$s taskset -c $((112+2*s)),$((113+2*s)) env OMP_NUM_THREADS=2 $G/bin/python -W ignore kp_batch.py $D $O --threads 2 --shard $s --nshard $NS --device cuda > $OUT/shard$s.log 2>&1 &
done
( while true; do sleep 120; tail -n 2 $OUT/shard*.log > $OUT/progress.txt; ls $O/*/*/*.npz $O/*/*/*/*.npz 2>/dev/null | wc -l >> $OUT/progress.txt; done ) & P=$!
for s in $(seq 0 $((NS-1))); do :; done; while pgrep -f "kp_batch.py.*--nshard $NS" >/dev/null; do sleep 60; done
kill $P; tail -n 3 $OUT/shard*.log
