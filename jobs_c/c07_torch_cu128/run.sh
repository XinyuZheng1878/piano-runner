# Swap env2's torch (CUDA 13 build; driver 570 = CUDA 12.8 cannot run it) for the newest CUDA 12.8 build.
# uv gives --extra-index-url priority over --index-url, so pytorch.org goes in --extra-index-url.
set -e
curl -s -m 30 https://download.pytorch.org/whl/cu128/torch/ | grep -o 'torch-[0-9.]*%2Bcu128-cp310-cp310-manylinux[^"#]*x86_64.whl' | sort -uV | tail -3
V=$(curl -s -m 30 https://download.pytorch.org/whl/cu128/torch/ | grep -o 'torch-[0-9.]*%2Bcu128-cp310' | sed 's/torch-//; s/%2Bcu128-cp310//' | sort -uV | tail -1)
echo "installing torch==$V+cu128"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
$W/uvbin/uv pip install --python $W/env2/bin/python --no-cache --reinstall-package torch "torch==$V+cu128" \
  --index-url "${INDEX_URL:-https://pypi.org/simple}" --extra-index-url https://download.pytorch.org/whl/cu128
$W/env2/bin/python -c "
import torch, time
print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize(); t = time.time()
for _ in range(50): y = x @ x
torch.cuda.synchronize(); print('matmul TFLOPS ~', round(50 * 2 * 4096**3 / (time.time() - t) / 1e12, 1))"
