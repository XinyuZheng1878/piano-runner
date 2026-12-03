# Why do rm75s_470_* show no eval after 1 h on B? processes, CPU, run dirs
uptime; free -g | head -2
ps -eo pid,etime,pcpu,rss,stat,args --sort=-pcpu | grep -E "train_ppo|rm75" | grep -v grep | head -30 | cut -c1-220
for r in rm75s_470_v3 rm75s_470_v0 rm75s_261_v3; do echo "== $r"; ls -la $W/runs/$r | head; done
nproc; ps -eo pcpu,args --sort=-pcpu | head -15 | cut -c1-160
