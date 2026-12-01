# What this GPU machine has, and whether our Python env can use the GPUs.
nproc; free -g | head -2; nvidia-smi; nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu --format=csv
$W/env/bin/python -c "
import torch, time
print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'available', torch.cuda.is_available(), 'n', torch.cuda.device_count())
if torch.cuda.is_available():
    x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize(); t = time.time()
    for _ in range(50): y = x @ x
    torch.cuda.synchronize(); print('matmul TFLOPS ~', round(50 * 2 * 4096**3 / (time.time() - t) / 1e12, 1))
"
