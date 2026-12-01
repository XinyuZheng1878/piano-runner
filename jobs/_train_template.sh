# Shared by training jobs: snapshot the code, train, mirror progress into $OUT every minute.
# Usage from a job: ARGS="..." source $CODE/../jobs/_train_template.sh
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/$JOB; mkdir -p $RUN
PY=$W/env2/bin/python; $PY -c 'import omnipiano' 2>/dev/null || PY=$W/env/bin/python   # env2 until it exists everywhere
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
OMP_NUM_THREADS=1 PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline $PY -W ignore \
  controller-baseline/train_ppo.py --out $RUN $ARGS 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
