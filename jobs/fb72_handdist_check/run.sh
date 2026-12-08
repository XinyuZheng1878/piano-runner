# Hand-likeness v2 (fb/handdist.py): distance to clean human posture (main, 2026-12-08; replaces the correct-vs-wrong classifier).
# Sanity gate first: leave-one-session-out, held-out clean human takes must score closer than the SAC expert rollouts in every session, pooled AUC >= 0.9. 2 cores.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$W/env2/bin/python; mkdir -p $W/handlike
HM=$(ls -d $W/human/shadow/2026*/ | sed 's#/$##' | paste -sd, -)
$PY -W ignore -c "import torch; torch.set_num_threads(2); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/handdist.py check --human $HM --experts $W/experts/e12 --out $OUT/handdist_check.json --model $W/handlike/handdist_ref_v1.npz 2>&1 | grep -v "fingering reward" | tail -30
ls -la $W/handlike
