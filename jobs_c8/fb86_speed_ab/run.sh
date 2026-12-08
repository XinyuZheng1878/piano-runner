# FB speed-up A/B (main, 2026-12-08; for future runs only, low priority): fb84_rsac_s0 config on the spare GPU4, 300k steps per variant, run one after another so GPU timings are comparable:
#   v0 as fb84 (CPU replay) | v1 replay + expert buffers on GPU | v2 v1 + TF32 | v3 v2 + bf16 autocast | v4 v3 + torch.compile (F/B/actor/critics; D not compiled: gradient penalty needs double backward)
# Compare profile.csv rows 200k-300k (update_s, replay_s) and losses in progress.csv. The winner then gets one 1M run vs fb84's 1M F1 (separate job).
# 17 cores (14 envs + 3 torch threads) like the other FB runs; waits for >= 17 free cores. GPU4: needs ~12 GB for the 2M-transition GPU replay; checked below.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=4
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1; cat $OUT/gpus_at_start.txt
FREE=$(nvidia-smi --id=4 --query-gpu=memory.free --format=csv,noheader,nounits); echo "GPU4 free MiB $FREE"
PY=$(cat $W/.gpu_py_c8)
# speed-flag unit tests (CPU): bf16 losses close to fp32, compile identical, state_dict keys unchanged
$PY -W ignore -m pytest -q controller-baseline/fb/test_speed_flags.py 2>&1 | tail -3
run(){ v=$1; shift; RUN=$W/runs/$JOB/$v; rm -rf $RUN; mkdir -p $RUN; echo "== $v $* $(date -u +%FT%TZ)"
  $PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
    --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --seed 0 \
    --envs 14 --steps 300000 --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 --experts $W/experts/e12 "$@" 2>&1 | grep --line-buffered -v 'fingering reward' | tail -4
  echo "rc ${PIPESTATUS[0]} $(date -u +%FT%TZ)"; mkdir -p $OUT/$v; cp -f $RUN/progress.csv $RUN/profile.csv $RUN/config.json $OUT/$v/ 2>/dev/null; nvidia-smi --id=4 --query-gpu=memory.used --format=csv,noheader >> $OUT/$v/gpu_mem_after.txt; }
run v0_base
if [ "$FREE" -ge 16000 ]; then
  run v1_gpubuf --buffer-device cuda
  run v2_tf32 --buffer-device cuda --tf32
  run v3_bf16 --buffer-device cuda --tf32 --amp bf16
  run v4_compile --buffer-device cuda --tf32 --amp bf16 --compile
else
  echo "GPU4 has only $FREE MiB free: GPU replay skipped"
  run v2_tf32 --tf32
  run v3_bf16 --tf32 --amp bf16
  run v4_compile --tf32 --amp bf16 --compile
fi
