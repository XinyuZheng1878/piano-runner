# Piano FB, seed-1 repeat on G: standard FB-CPR (--reg 0.01 --aux 0). Disables torch's native bmm triton override (G has no C compiler). (relaunch after the machine restart, resumes fbg2_cpr_s1); utd 1.0 to keep the GPU busy (platform reclaims idle GPUs)
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
E=$W/experts/e12; RUN=$W/runs/fbg2_cpr_s1; mkdir -p $RUN
until [ -f $W/.gpu_py_g ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_g)
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --experts $E --out $RUN \
  --envs 8 --seed 1 --steps 30000000 --device cuda --torch-threads 3 --reg 0.01 --aux 0 --utd 1.0 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
