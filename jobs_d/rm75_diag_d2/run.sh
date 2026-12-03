# Diagnose stalled RM75 runs: process state/CPU, run dir freshness.
date -u; uptime; nproc
echo "--- top"; top -bn1 | head -40 | cut -c1-160
echo "--- train procs"; for p in $(pgrep -f "train_ppo.py|multiprocessing"); do echo "$p $(ps -o stat=,pcpu=,etime=,wchan:20= -p $p) $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-120)"; done | head -60
echo "--- run dirs"; for r in rm75s_ode rm75s_twinkle rm75t_470_v3 rm75s_ode300 rm75s_twinkle300 rm75s_470_v0b rm75s_261_v3b v3_261; do echo "== $r"; ls -la --time-style=+%H:%M $W/runs/$r 2>/dev/null | tail -6; done
echo "--- runner logs"; for d in $W/.runner_state_d/rm75* $W/.runner_state_d/v3_261; do [ -f $d/exit ] && continue; echo "== $d"; tail -3 $d/log.txt | cut -c1-200; done
echo "--- dmesg"; dmesg 2>/dev/null | tail -5
