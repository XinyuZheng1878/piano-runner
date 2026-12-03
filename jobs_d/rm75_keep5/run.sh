# Keeps, per simple-song RM75 run, the checkpoint whose exported 20 Hz real-robot file (rm75-plan/export.py) plays best
# OPEN-LOOP and under calibration error: score = mean F1 of the file replayed in the sim (replay_sim.py) clean and with
# +-0.004 rad offsets on right-arm joints 1 and 2. Every new eval >= 0.85 is exported and scored; kept if the score beats
# the kept one. Files: $W/exports/<run>_robust.{zip,npz,csv,score} and copies in results/rm75_keep5/. 1 thread.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
PY=$W/env2/bin/python; RW=$W/ros2_ws; E=$W/exports; mkdir -p $E
export ROBOT=rm75 RM75_RES_ARM=0.01 RM75_RES_HAND=0.1 RM75_SONGS=$SNAP/rm75-plan/songs OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PIG_DIR=$W/omnipiano/omnipiano/envs/robopianist/music/data/pig_single_finger
export PYTHONPATH=$RW/third_party/robopianist:$SNAP/controller-baseline:$SNAP/stubs
# run:clip:plan:freeze (freeze=1 for runs trained with RM75_FREEZE_UNUSED=1)
RUNS="rm75s_twinkle_dr:2:plan_2.npz:1 rm75s_ode300_dr:1:plan_1.npz:1 rm75s_ode_b:0:plan_0b.npz:0 rm75s_twinkle300:3:plan_3.npz:0"
while true; do
  for x in $RUNS; do
    IFS=: read r clip planf frz <<< "$x"; R=$W/runs/$r; [ -f $R/progress.csv ] || continue
    n=$(wc -l < $R/progress.csv); seen=$(cat $E/${r}_robust.seen 2>/dev/null || echo 0); [ "$n" -gt "$seen" ] || continue
    echo $n > $E/${r}_robust.seen
    last=$(tail -1 $R/progress.csv | cut -d, -f4)
    python3 -c "import sys; sys.exit(0 if $last >= 0.85 else 1)" || continue
    sleep 45; T=$E/${r}_cand; cp -f $R/ckpt.zip $T.zip
    RM75_FREEZE_UNUSED=$frz RM75_PLAN=$SNAP/rm75-plan/songs/$planf $PY -W ignore rm75-plan/export.py --run $R --ckpt $T.zip \
      --clips rm75-plan/songs/clips.json --clip $clip --out $T > /dev/null 2>&1 || continue
    sc=""; for off in "" 1:0.004 1:-0.004 2:0.004 2:-0.004; do
      f=$($PY -W ignore rm75-plan/replay_sim.py --npz $T.npz --clips rm75-plan/songs/clips.json --clip $clip --offset "$off" 2>&1 | tail -1 | python3 -c "import json,sys; print(json.loads(sys.stdin.read())['replay_f1'])")
      sc="$sc $f"; done
    mean=$(python3 -c "import sys; v=[float(x) for x in '$sc'.split()]; print(round(sum(v)/len(v),4))")
    kept=$(cat $E/${r}_robust.score 2>/dev/null | cut -d' ' -f1 || echo 0); kept=${kept:-0}
    echo "$(date -u +%T) $r eval $last file [clean, j1+, j1-, j2+, j2-]:$sc mean $mean (kept $kept)"
    if python3 -c "import sys; sys.exit(0 if $mean > $kept else 1)"; then
      for ext in zip npz csv; do cp -f $T.$ext $E/${r}_robust.$ext; done; echo "$mean eval $last$sc" > $E/${r}_robust.score
      cp -f $E/${r}_robust.csv $E/${r}_robust.npz $E/${r}_robust.score $OUT/; echo "  -> kept"
    fi
  done
  sleep 60
done
