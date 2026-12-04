# Continue mozart (clip 261) from 3M to 6M steps on A: the C8 run finished 3M (eval still rising) while C8 stopped reporting. Same run dir, resumes from its checkpoint. 6 envs + 4 torch threads = 10 cores.
# New sim (RM75 + L20), residual RL on the score-driven plan (rm75-plan/plan.py; plan alone F1 0.57 on 470, 0.25 on 261),
# small residual: arm 0.01, hand 0.1 of the action range (0.05 / 0.5 wrecked the plan at once). Reward v3, clip 261. Moved to C8 (A quota); same run dir, resumes from its checkpoint. Pinned to 102-111.
REV=847a79a37c676ee28d082e08989a4cc8bf67f636
RW=$W/ros2_ws
if [ ! -d $RW/.git ]; then git clone -q -b humble https://github.com/changchuanyong/ros2_ws.git $RW; fi
[ "$(git -C $RW rev-parse HEAD 2>/dev/null)" = "$REV" ] && SKIPGIT=1
[ -n "$SKIPGIT" ] || (cd $RW && git fetch -q origin humble && git checkout -q $REV) || exit 1
echo "ros2_ws at $(cd $RW && git rev-parse HEAD)"
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/rm75s_261_v3; mkdir -p $RUN; PY=$W/env2/bin/python; export CUDA_VISIBLE_DEVICES=""
export RM75_RES_ARM=0.01 RM75_RES_HAND=0.1 RM75_PLAN=$SNAP/rm75-plan/plan_261.npz ROBOT=rm75 PIG_DIR=$W/omnipiano/omnipiano/envs/robopianist/music/data/pig_single_finger
export PYTHONPATH=$RW/third_party/robopianist:$SNAP/controller-baseline:$SNAP/stubs
(cd /tmp && $PY -c 'import robopianist, rm75_env; print("env ok", robopianist.__file__)') 2>&1 | tail -2
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
OMP_NUM_THREADS=1 $PY -W ignore controller-baseline/train_ppo.py --out $RUN --algo sac --reward v3 --finger-ahead \
  --clips controller-baseline/out/clips.json --clip 261 --steps 6000000 --eval-every 50000 --envs 6 --torch-threads 4 2>&1 \
  | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
