# Piano FB on H: pure FB, 5x more gradient updates per env step (uses the GPU much more). Disables torch's native bmm triton override (no C compiler). (relaunch after the machine restart, resumes fbh0_pure_utd05)
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
E=$W/experts/e12; RUN=$W/runs/fbh0_pure_utd05; mkdir -p $RUN
PY=$W/env2/bin/python
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --experts $E --out $RUN \
  --envs 8 --steps 30000000 --device cuda --torch-threads 3 --reg 0 --aux 0 --utd 0.5 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
