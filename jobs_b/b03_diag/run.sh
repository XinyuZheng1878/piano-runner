for j in b_tw_official_3 b_tw_ours_3 b_sp470_ot_3; do echo "== $j"; cat $W/.runner_state_b/$j/pid; ls -la $W/.runner_state_b/$j/; tail -3 $W/.runner_state_b/$j/log.txt; done
ps -eo pid,etime,pcpu,args | grep -E "train_ppo|python|bash -c" | grep -v grep | cut -c1-180 | head -20; uptime
