# Shared by training jobs: snapshot the code, train, mirror progress into $OUT every minute.
# Usage from a job: ARGS="..." source $CODE/../jobs/_train_template.sh
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/${RUNNAME:-$JOB}; mkdir -p $RUN   # RUNNAME: continue an earlier run from its checkpoint
# First env that imports here: env2 (CUDA torch), env_cpu (CPU torch), env (machine A only). Wait up to 1 h
# for one to be ready (they are built by other jobs on the shared disk).
PY=""; for i in $(seq 1 60); do
  for e in env2 env_cpu env; do PYTHONPATH=$SNAP/omnipiano-setup $W/$e/bin/python -c 'import omnipiano, torch' 2>/dev/null && { PY=$W/$e/bin/python; break 2; }; done
  echo "waiting for a python env ($i)"; sleep 60; done
[ -n "$PY" ] || { echo "no python env"; exit 127; }; echo "using $PY"
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
OMP_NUM_THREADS=1 PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline $PY -W ignore \
  controller-baseline/train_ppo.py --out $RUN $ARGS 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
