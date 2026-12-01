# torch 2.11 + CUDA 12.8 for env2, everything from download.pytorch.org (it also hosts torch's dependencies;
# ~11 MB/s here, while the platform mirror gives ~0.4 MB/s for the big nvidia wheels).
set -e
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_CACHE_DIR=$W/.uv_cache_c9
$W/uvbin/uv pip install --python $W/env2/bin/python --reinstall-package torch "torch==2.11.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128
cd /tmp && $W/env2/bin/python -c "
import torch, time
print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize(); t = time.time()
for _ in range(50): y = x @ x
torch.cuda.synchronize(); print('matmul TFLOPS ~', round(50 * 2 * 4096**3 / (time.time() - t) / 1e12, 1))"
