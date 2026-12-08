# Hand-likeness classifier (fb/handlike.py): correct vs posture_kind=错误 human takes, leave-one-performer/session-out AUC gate. 2 cores.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$W/env2/bin/python; mkdir -p $W/handlike
HM=$(ls -d $W/human/shadow/2026*/ | sed 's#/$##' | paste -sd, -)
$PY -W ignore -c "import torch; torch.set_num_threads(2); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/handlike.py train --dirs $HM --out $W/handlike/model_v1.npz --report $OUT/handlike_cv.json 2>&1 | grep -v "fingering reward" | tail -30
cp $W/handlike/model_v1.npz $OUT/ 2>/dev/null; cat $OUT/handlike_cv.json
