# New sim (RM75 + L20), residual RL: the policy adds a small correction (arm 0.05, hand 0.5 of the action range) to a
# score-driven plan (rm75-plan/plan.py; plan alone F1 0.57 on 470, 0.25 on 261). Reward v3, clip 261.
REV=847a79a37c676ee28d082e08989a4cc8bf67f636
RW=$W/ros2_ws
if [ ! -d $RW/.git ]; then git clone -q -b humble https://github.com/changchuanyong/ros2_ws.git $RW; fi
for i in 1 2 3; do [ -f $RW/.git/index.lock ] && sleep 20; done; rm -f $RW/.git/index.lock
(cd $RW && git fetch -q origin humble && git checkout -q $REV) || exit 1
echo "ros2_ws at $(cd $RW && git rev-parse HEAD)"
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/$JOB; mkdir -p $RUN; PY=$W/env2/bin/python
export RM75_PLAN=$SNAP/rm75-plan/plan_261.npz ROBOT=rm75 PIG_DIR=$W/omnipiano/omnipiano/envs/robopianist/music/data/pig_single_finger
export PYTHONPATH=$RW/third_party/robopianist:$SNAP/controller-baseline:$SNAP/stubs
(cd /tmp && $PY -c 'import robopianist, rm75_env; print("env ok", robopianist.__file__)') 2>&1 | tail -2
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
OMP_NUM_THREADS=1 $PY -W ignore controller-baseline/train_ppo.py --out $RUN --algo sac --reward v3 --finger-ahead \
  --clips controller-baseline/out/clips.json --clip 261 --steps 3000000 --eval-every 50000 --envs 6 --torch-threads 4 2>&1 \
  | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
