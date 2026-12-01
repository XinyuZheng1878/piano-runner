# env2 already has everything but a torch the 570 driver can run: swap in the CUDA 12.8 build from pytorch.org.
# PyPI itself is unreachable here; the platform mirror ($INDEX_URL) serves everything else.
set -e
export UV_CACHE_DIR=$W/.uv_cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
$W/uvbin/uv pip install --python $W/env2/bin/python --reinstall-package torch torch \
  --index-url https://download.pytorch.org/whl/cu128 --extra-index-url "${INDEX_URL:-https://pypi.org/simple}" --index-strategy unsafe-best-match
$W/env2/bin/python -c "
import torch, time, omnipiano
print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize(); t = time.time()
for _ in range(50): y = x @ x
torch.cuda.synchronize(); print('matmul TFLOPS ~', round(50 * 2 * 4096**3 / (time.time() - t) / 1e12, 1))"
