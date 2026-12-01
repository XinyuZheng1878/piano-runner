# Build a Python env that works on every machine: uv and Python live on the shared disk ($W), not in /root.
# torch is the CUDA 12.8 build (driver 570 on the 4090 machine); it also runs on CPU-only machines.
set -e
export UV_INSTALL_DIR=$W/uvbin UV_PYTHON_INSTALL_DIR=$W/uv_python UV_CACHE_DIR=$W/.uv_cache UV_LINK_MODE=copy
[ -x $W/uvbin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh
U=$W/uvbin/uv
$U python install 3.10
rm -rf $W/env2; $U venv $W/env2 --python 3.10
$U pip install --python $W/env2/bin/python -q "dm_control>=1.0.16" "dm_env_wrappers>=0.0.11" "mujoco>=3.1.1" \
  "mujoco_utils>=0.0.6" "note_seq>=0.0.5" "pretty_midi>=0.2.10" termcolor tqdm scikit-learn "shimmy[dm_control]" \
  gymnasium "pettingzoo==1.24.3" numpy stable-baselines3 sb3-contrib tensorboard Pillow matplotlib
$U pip install --python $W/env2/bin/python -q --reinstall --torch-backend=cu128 torch
$U pip install --python $W/env2/bin/python -q --no-deps -e $W/omnipiano
$W/env2/bin/python -c "
import torch, mujoco, omnipiano
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), torch.cuda.device_count())
print('mujoco', mujoco.__version__)
import time; x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize(); t = time.time()
for _ in range(50): y = x @ x
torch.cuda.synchronize(); print('matmul TFLOPS ~', round(50 * 2 * 4096**3 / (time.time() - t) / 1e12, 1))
"
