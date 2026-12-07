# resume of fb40_human after C8 restart (same RUN dir and old code snapshot)
# FB-CPR with SAC experts + 107 clean human takes (12-02) as discriminator data
SNAP=$W/snap/fb40_human; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
E=$W/experts/e12,$W/human/shadow/20261202; RUN=$W/runs/fb40_human; mkdir -p $RUN
until [ -f $W/.gpu_py_c8 ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_c8)
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --experts $E --out $RUN \
  --envs 14 --steps 30000000 --device cuda --torch-threads 3 --disc-kin --reg 0.01 --aux 0 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
