# Piano FB-CPR, --reg 0.01 --aux 0 (12 specialists as CPR experts, 10 held-out pieces for zero-shot eval).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
E=$W/experts/e12; RUN=$W/runs/$JOB; mkdir -p $RUN
until [ -f $W/.gpu_py_g ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_g)
until $PY -c "import numpy as np,glob,sys; f=glob.glob('$E/*.npz'); sys.exit(0 if len(f)>=12 and all('act' in np.load(x).files for x in f) else 1)" 2>/dev/null; do echo "waiting for experts"; sleep 60; done
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --experts $E --out $RUN \
  --envs 8 --steps 30000000 --device cuda --torch-threads 4 --reg 0.01 --aux 0 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
