# T-B: Czerny 599 No.65 (PLAYER_02), 8 s segment ep 2 (52 notes, two-hand span of 50 keys)
# Gate (main, 2026-12-08, effective from this run): median F1 >= 0.80 over 10 perturbed starts; adjacent wrong-press rate <= 50% of press-IK on the same starts; penetration no worse than press-IK on the same starts (fraction of frames with a hand geom > 1 mm inside a key, and max depth); no frame of any start deeper than max(5 mm, press-IK's deepest start on the same starts). Replaces fb93_track_b (5 mm cap sat at press-IK's own depth on T-B).
# PLAN.md route 4 gate: residual SAC tracker (fb/track_human_rl.py), 14 envs + 3 torch threads = 17 cores, CPU only. 2k-step smoke first.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$W/env2/bin/python; RUN=$W/runs/$JOB; mkdir -p $RUN
TAKE="$W/human/shadow/20261024/PLAYER_02__车尔尼_599_No.65_TIME_1M12S_BPM_80_1反复.npz"; ls -la "$TAKE"; grep "$(basename "$TAKE")" "$(dirname "$TAKE")/posture.tsv"
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
if [ ! -f $RUN/smoke/progress.csv ]; then
  $PY -W ignore fb/track_human_rl.py --take "$TAKE" --ep 2 --out $RUN/smoke --smoke 2>&1 | grep -v 'fingering reward' | tail -5
  cp $RUN/smoke/progress.csv $OUT/smoke_progress.csv; cp $RUN/smoke/gate.json $OUT/smoke_gate.json
fi
( while true; do cp -f $RUN/progress.csv $RUN/gate.json $RUN/baseline.json $OUT/ 2>/dev/null; sleep 120; done ) & COPIER=$!
$PY -W ignore fb/track_human_rl.py --take "$TAKE" --ep 2 --out $RUN --steps 10000000 --envs 14 --torch-threads 3 --eval-every 100000 --n-starts 10 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/gate.json $RUN/baseline.json $OUT/ 2>/dev/null; ls -la $RUN; kill $COPIER; exit $rc
