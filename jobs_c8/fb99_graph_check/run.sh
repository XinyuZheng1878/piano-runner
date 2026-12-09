# Rerun of fb98 (capture failed: boolean-mask indexing syncs; now index tensors). fb97: no pytest -> stub. CUDA-graph update (--graph, fb/graph_update.py; main 2026-12-09, for future runs only). Step 1: GPU equivalence test (eager vs graphed, 20 fixed batches + fixed noise,
# losses/params within 1e-4) and ms/update for both on the full-size agent. Step 2, only if step 1 passes: fb84 config + --graph to 1M (compare unseen F1 with fb84's 1M, paired).
# Waits for a C8 GPU with >= 5 GB free (other project holds ~42 GB per GPU). Step 1 ~1 core; step 2 (17 cores) waits until at most 4 FB trainings run on C8 (core budget ~100).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
RUN=$W/runs/$JOB; mkdir -p $RUN
until G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=5120{print $1; exit}'); [ -n "$G" ]; do echo "$(date -u +%FT%TZ) no GPU with 5 GB free"; sleep 600; done
export CUDA_VISIBLE_DEVICES=$G; echo "GPU $G"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1
PY=$(cat $W/.gpu_py_c8)
cd controller-baseline
$PY -W ignore -c "
import sys, types, torch; torch.backends.python_native.disable_operations('bmm')
pt = types.ModuleType('pytest'); idm = lambda *a, **k: (lambda f: f); pt.mark = types.SimpleNamespace(parametrize=idm, skipif=idm); sys.modules['pytest'] = pt  # env2 has no pytest
from fb import test_graph_update as T
T.test_update_is_deterministic_given_noise(); T.test_draw_noise_source_distribution_and_permutation()
for e in [(), ('--aux', '.5', '--q-loss', '.1', '--disc-relative', '--disc-kin')]: T.test_eager_update_variants_are_finite(e)
T.test_cuda_graph_matches_eager_and_reports_speed(); print('GRAPH TEST PASSED')" 2>&1 | grep -v 'fingering reward' | tee $OUT/graph_test.txt | tail -30
grep -q "GRAPH TEST PASSED" $OUT/graph_test.txt || exit 1
cd ..
until [ $(pgrep -fc 'fb/train_fb.py --clips') -le 4 ]; do echo "$(date -u +%FT%TZ) $(pgrep -fc 'fb/train_fb.py --clips') FB runs on C8: waiting for a 17-core slot"; sleep 900; done
( while true; do cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
  --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --seed 0 \
  --envs 14 --steps 1000000 --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 --experts $W/experts/e12 --graph 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $OUT/ 2>/dev/null; kill $COPIER; exit $rc
