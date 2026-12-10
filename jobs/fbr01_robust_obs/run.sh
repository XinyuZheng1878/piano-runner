# Real-robot input check (main 2026-12-10): fb/robust_eval.py on the latest checkpoints of fb84 (R-sac s0), fb85 (R-sac s1) and fb101 (planner arm s0),
# 40 unseen segments, clean vs MIDI-like keys / no keys / encoder noise / 1-2 step latency / all combined. Read-only on the run dirs (ckpt copied first). 8 cores on A, CPU.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$W/env2/bin/python; ls -la $W/runs/fb84_rsac_s0/ckpt.pt $W/runs/fb85_rsac_s1/ckpt.pt $W/runs/fb101_plan7_s0/ckpt.pt
$PY -W ignore -c "import torch; torch.set_num_threads(2); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/robust_eval.py \
  --run $W/runs/fb84_rsac_s0 --run $W/runs/fb85_rsac_s1 --run $W/runs/fb101_plan7_s0 \
  --eval-clips out/eval_clips.json --out $OUT/robust.json --envs 8 2>&1 | grep -v "fingering reward"
exit ${PIPESTATUS[0]}
