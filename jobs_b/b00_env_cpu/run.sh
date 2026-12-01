# CPU-only Python env on the shared disk (works on every machine; for the CPU machines).
set -e
export UV_INSTALL_DIR=$W/uvbin UV_PYTHON_INSTALL_DIR=$W/uv_python UV_CACHE_DIR=$W/.uv_cache_b UV_LINK_MODE=copy
[ -x $W/uvbin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh
U=$W/uvbin/uv; $U python install 3.10
rm -rf $W/env_cpu; $U venv $W/env_cpu --python 3.10
$U pip install --python $W/env_cpu/bin/python --torch-backend=cpu torch "dm_control>=1.0.16" "dm_env_wrappers>=0.0.11" \
  "mujoco>=3.1.1" "mujoco_utils>=0.0.6" "note_seq>=0.0.5" "pretty_midi>=0.2.10" termcolor tqdm scikit-learn \
  "shimmy[dm_control]" gymnasium "pettingzoo==1.24.3" numpy stable-baselines3 sb3-contrib tensorboard Pillow matplotlib
$U pip install --python $W/env_cpu/bin/python --no-deps -e $W/omnipiano
$W/env_cpu/bin/python -c "import torch, mujoco, omnipiano; print('ok', torch.__version__, mujoco.__version__)"
