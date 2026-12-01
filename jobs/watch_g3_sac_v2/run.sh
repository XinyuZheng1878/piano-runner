# Mirror the progress of the gate-3 SAC run that was started by hand in tmux session "b".
R=$W/runs/g3_sac_v2
for i in $(seq 1 2000); do
  cp -f $R/progress.csv $R/config.json $OUT/ 2>/dev/null
  tail -n 20 $W/runs_g3_sac_v2.log > $OUT/train_log_tail.txt 2>/dev/null
  sleep 60
done
