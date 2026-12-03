# Coordination probe: real CPU quota, GPUs, and who is using them (read-only).
echo "cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none) | cfs: $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)/$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null) | nproc $(nproc)"
python3 -c "import os; print('sched_getaffinity', len(os.sched_getaffinity(0)))"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null || echo "no GPU"
uptime; top -bn1 | head -5 | tail -3
ps -eo pcpu,args --sort=-pcpu | head -40 | cut -c1-160
