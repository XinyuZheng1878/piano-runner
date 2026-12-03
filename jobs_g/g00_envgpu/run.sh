# Separate GPU env (envgpu): own torch 2.11+cu128 (driver 12.8), everything else borrowed from env2 via a .pth file.
# env2 itself stays untouched (CPU machines share it).
set -e
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_CACHE_DIR=$W/.uv_cache_c9
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nproc
if [ ! -f $W/envgpu/OK ]; then
  rm -rf $W/envgpu
  $W/uvbin/uv venv --python $W/env2/bin/python $W/envgpu
  SP=$($W/envgpu/bin/python -c "import site; print(site.getsitepackages()[0])")
  echo "$W/env2/lib/python3.10/site-packages" > $SP/zz_env2.pth
  $W/uvbin/uv pip install --python $W/envgpu/bin/python "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
fi
cd /tmp && $W/envgpu/bin/python -c "
import torch, time
print('torch', torch.__version__, torch.__file__, torch.cuda.is_available(), torch.cuda.device_count())
x = torch.randn(8192, 8192, device='cuda'); torch.cuda.synchronize(); t = time.time()
for _ in range(20): y = x @ x
torch.cuda.synchronize(); print('TFLOPS', 20 * 2 * 8192**3 / (time.time() - t) / 1e12)
import omnipiano, stable_baselines3; print('omnipiano ok')
"
touch $W/envgpu/OK
