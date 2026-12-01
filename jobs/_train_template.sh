# Shared by training jobs: snapshot the code, train, mirror progress into $OUT every minute.
# Usage from a job: ARGS="..." source $CODE/../jobs/_train_template.sh
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/${RUNNAME:-$JOB}; mkdir -p $RUN   # RUNNAME: continue an earlier run from its checkpoint
# Python env: PYENV from the job (env2 = shared, works on every machine; env = machine A only).
PY=$W/${PYENV:-env2}/bin/python
# omnipiano + robopianist straight from the shared source tree (env2 has no editable install of it)
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs
(cd /tmp && $PY -c 'import omnipiano, robopianist, torch; print("env ok", torch.__version__)') 2>&1 | tail -2
echo "using $PY"
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
OMP_NUM_THREADS=1 $PY -W ignore \
  controller-baseline/train_ppo.py --out $RUN $ARGS 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
