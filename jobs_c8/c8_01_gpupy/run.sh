# Pick the GPU python for machine C (8 GPU) and write its path to $W/.gpu_py_c8.
# Newer driver (CUDA 13.x): env2's own torch (cu130) works as is. Otherwise: separate envgpu with torch cu128.
set -e
export PYTHONPATH=$CODE/omnipiano-setup:$CODE/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; nproc
cd /tmp
if $W/env2/bin/python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  PY=$W/env2/bin/python
else
  export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_CACHE_DIR=$W/.uv_cache_c9
  if [ ! -f $W/envgpu/OK ]; then
    rm -rf $W/envgpu; $W/uvbin/uv venv --python $W/env2/bin/python $W/envgpu
    SP=$($W/envgpu/bin/python -c "import site; print(site.getsitepackages()[0])")
    echo "$W/env2/lib/python3.10/site-packages" > $SP/zz_env2.pth
    $W/uvbin/uv pip install --python $W/envgpu/bin/python "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
    touch $W/envgpu/OK
  fi
  PY=$W/envgpu/bin/python
fi
$PY -c "
import torch, time
print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())
x = torch.randn(8192, 8192, device='cuda'); torch.cuda.synchronize(); t = time.time()
for _ in range(20): y = x @ x
torch.cuda.synchronize(); print('TFLOPS', 20 * 2 * 8192**3 / (time.time() - t) / 1e12)
import omnipiano, stable_baselines3; print('omnipiano ok')
"
echo $PY > $W/.gpu_py_c8; echo "GPU python: $PY"
