# (v4: per-run freeze flag) (v3: robustness runs; file also replayed with +-0.004 rad joint offsets) (v2: one-hand pieces hold the unused arm and hand at home.) Keeps the best checkpoint of each simple-song RM75 run and exports it as the 20 Hz real-robot command file
# (rm75-plan/export.py), then checks the file by open-loop replay in the sim (replay_sim.py). Light: 1 thread, runs
# only when a run posts a new best score. Files: $W/exports/<run>_best.{npz,csv,zip} and copies in results/rm75_keep/.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
PY=$W/env2/bin/python; RW=$W/ros2_ws; E=$W/exports; mkdir -p $E
export ROBOT=rm75 RM75_RES_ARM=0.01 RM75_RES_HAND=0.1 RM75_SONGS=$SNAP/rm75-plan/songs OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PIG_DIR=$W/omnipiano/omnipiano/envs/robopianist/music/data/pig_single_finger
export PYTHONPATH=$RW/third_party/robopianist:$SNAP/controller-baseline:$SNAP/stubs
# run name, clip, plan file
# run:clip:plan:freeze (freeze=1 for runs trained with RM75_FREEZE_UNUSED=1, so the export rollout matches training)
RUNS="rm75s_twinkle_dr:2:plan_2.npz:1 rm75s_ode300_dr:1:plan_1.npz:1 rm75s_ode_b:0:plan_0b.npz:0 rm75s_twinkle300:3:plan_3.npz:0"
while true; do
  for x in $RUNS; do
    IFS=: read r clip planf frz <<< "$x"; R=$W/runs/$r; [ -f $R/progress.csv ] || continue
    last=$(tail -1 $R/progress.csv | cut -d, -f4); best=$(cat $E/${r}_best.f1 2>/dev/null || echo 0);
    redo=0; [ "$frz" = 1 ] && [ -f $E/${r}_best.zip ] && [ ! -f $E/${r}_v4 ] && { redo=1; touch $E/${r}_v4; }  # re-export the kept best with the freeze fix
    if [ $redo = 1 ] || python3 -c "import sys; sys.exit(0 if $last > $best else 1)"; then
      if [ $redo = 0 ]; then sleep 45; cp -f $R/ckpt.zip $E/${r}_best.zip; echo $last > $E/${r}_best.f1; fi
      RM75_FREEZE_UNUSED=$frz RM75_PLAN=$SNAP/rm75-plan/songs/$planf $PY -W ignore rm75-plan/export.py --run $R --ckpt $E/${r}_best.zip \
        --clips rm75-plan/songs/clips.json --clip $clip --out $E/${r}_best 2>&1 | tail -1
      $PY -W ignore rm75-plan/replay_sim.py --npz $E/${r}_best.npz --clips rm75-plan/songs/clips.json --clip $clip 2>&1 | tail -1
      for off in 1:0.004 1:-0.004 2:0.004 2:-0.004; do echo "offset $off $($PY -W ignore rm75-plan/replay_sim.py --npz $E/${r}_best.npz --clips rm75-plan/songs/clips.json --clip $clip --offset $off 2>&1 | tail -1)"; done
      cp -f $E/${r}_best.csv $E/${r}_best.npz $E/${r}_best.f1 $OUT/ 2>/dev/null
      echo "$(date -u +%T) $r eval $last saved"
    fi
  done
  sleep 120
done
