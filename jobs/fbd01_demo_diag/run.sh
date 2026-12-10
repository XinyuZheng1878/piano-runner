# Why planner demos slow FB-CPR early (main 2026-12-10): fb/diag_demo.py on the latest checkpoints of fb101/fb102 (planner arm) and fb84/fb85 (R-sac),
# each scored on SAC-expert, planner-demo and fresh on-policy transitions. Read-only on the run dirs (ckpt copied first). 4 cores on A, CPU.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=$W/env2/bin/python; ls -la $W/runs/fb101_plan7_s0/ckpt.pt $W/runs/fb102_plan7_s1/ckpt.pt $W/runs/fb84_rsac_s0/ckpt.pt $W/runs/fb85_rsac_s1/ckpt.pt
$PY -W ignore -c "import torch; torch.set_num_threads(4); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/diag_demo.py \
  --run $W/runs/fb101_plan7_s0 --run $W/runs/fb102_plan7_s1 --run $W/runs/fb84_rsac_s0 --run $W/runs/fb85_rsac_s1 \
  --experts $W/experts/e12,$W/experts/planner_f07 --plan-dir $W/experts/planner_f07 --clips out/clips.json --eval-clips out/eval_clips.json \
  --out $OUT/diag.json --n 4096 --roll-steps 400 --roll-envs 8 --device cpu 2>&1 | grep -v "fingering reward"
exit ${PIPESTATUS[0]}
