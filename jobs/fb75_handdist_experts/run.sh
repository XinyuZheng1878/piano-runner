# Hand-likeness (handdist v2 reference) of the expert sets, per episode: SAC experts e12, planner demos planner_v1 (fb74, kept clips only), clean human takes (in-reference, for scale).
# Main 2026-12-08: if planner hand shape is farther from human than SAC's, the next round adds a variant with planner demos as action transitions only (--d-exclude).
# Waits for fb74 (same machine) to finish. 2 cores.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$W/env2/bin/python
while pgrep -f record_planner.py > /dev/null; do sleep 60; done
$PY -W ignore -c "import torch; torch.set_num_threads(2); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/handdist.py experts --ref $W/handlike/handdist_ref_v2.npz --out $OUT/handdist_experts.json \
  --group sac=$W/experts/e12 --group planner=$W/experts/planner_v1 --group human_1126=$W/human/shadow/20261126 2>&1 | grep -v "fingering reward" | tail -60
