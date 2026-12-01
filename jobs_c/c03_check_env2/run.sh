ls $W/.runner_state_c/c01_env2/; cat $W/.runner_state_c/c01_env2/exit 2>/dev/null; ps -p $(cat $W/.runner_state_c/c01_env2/pid) -o pid,etime,args 2>&1 | cut -c1-150
ps -eo pid,ppid,etime,args | grep -v grep | grep -E "c01|uv|python" | cut -c1-200
$W/env2/bin/python -c "
import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available())
import mujoco, omnipiano, stable_baselines3; print('mujoco', mujoco.__version__, 'sb3', stable_baselines3.__version__)" 2>&1 | tail -3
cat ~/.config/uv/uv.toml /etc/uv/uv.toml ~/.pip/pip.conf /etc/pip.conf 2>/dev/null | head; env | grep -i -E "index|proxy" | cut -c1-120
