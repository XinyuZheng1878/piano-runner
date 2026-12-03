# Our sim (RM75 + L20): robustness fine-tune of rm75s_ode300 (from its best checkpoint): random arm joint offset per episode (std 0.004 rad ~ a few mm at the fingertip) + 0.001 rad noise per step, unused hand frozen. Eval stays clean.
# the score-driven plan (plan alone F1 0.54), small residual (arm 0.01, hand 0.1), any finger (fingering ot), reward v3.
REV=847a79a37c676ee28d082e08989a4cc8bf67f636
RW=$W/ros2_ws
if [ ! -d $RW/.git ]; then git clone -q -b humble https://github.com/changchuanyong/ros2_ws.git $RW; fi
[ "$(git -C $RW rev-parse HEAD 2>/dev/null)" = "$REV" ] && SKIPGIT=1
[ -n "$SKIPGIT" ] || (cd $RW && git fetch -q origin humble && git checkout -q $REV) || exit 1
echo "ros2_ws at $(cd $RW && git rev-parse HEAD)"
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/$JOB; mkdir -p $RUN; [ -f $RUN/ckpt.zip ] || { cp $W/exports/rm75s_ode300_best.zip $RUN/ckpt.zip; cp $W/runs/rm75s_ode300/state.json $RUN/; }; PY=$W/env2/bin/python
export RM75_DR_ARM=0.004 RM75_DR_NOISE=0.001 RM75_FREEZE_UNUSED=1 RM75_RES_ARM=0.01 RM75_RES_HAND=0.1 RM75_SONGS=$SNAP/rm75-plan/songs RM75_PLAN=$SNAP/rm75-plan/songs/plan_1.npz ROBOT=rm75 PIG_DIR=$W/omnipiano/omnipiano/envs/robopianist/music/data/pig_single_finger
export PYTHONPATH=$RW/third_party/robopianist:$SNAP/controller-baseline:$SNAP/stubs
(cd /tmp && $PY -c 'import robopianist, rm75_env; print("env ok", robopianist.__file__)') 2>&1 | tail -2
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
OMP_NUM_THREADS=1 $PY -W ignore controller-baseline/train_ppo.py --out $RUN --algo sac --reward v3 --finger-ahead \
  --clips rm75-plan/songs/clips.json --clip 1 --fingering ot --steps 3000000 --eval-every 50000 --envs 6 --torch-threads 3 2>&1 \
  | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
