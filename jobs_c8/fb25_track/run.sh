# Piano FB-CPR (code after Gemini-review fixes): score-tracking only rollouts + aux  (--reg 0.01 --aux 1 --track-prob 1.0 --ratio-score 0.7 --ratio-goal 0.05 --ratio-expert 0.15)
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=5
E=$W/experts/e12; RUN=$W/runs/$JOB; mkdir -p $RUN
until [ -f $W/.gpu_py_c8 ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_c8)
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --experts $E --out $RUN \
  --envs 14 --steps 30000000 --device cuda --torch-threads 3 --reg 0.01 --aux 1 --track-prob 1.0 --ratio-score 0.7 --ratio-goal 0.05 --ratio-expert 0.15 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
