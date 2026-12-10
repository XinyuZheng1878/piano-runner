# Fix for the early planner-demo lag (main 2026-12-10, diagnosis fbd01): fb101 pooled planner rows into --mix-expert, cutting SAC expert rows from 10% to 4.7% of each FB batch.
# Same as fb101 (seed 0, e12 + planner_f07 act-only, 30M) but --act-only-mix 0.0535: SAC experts keep their 10% share, planner rows get the same ~5.4% fb101 gave them, on top. Paired vs fb101 and R-sac seed 0.
# Waits for >= 17 free C8 cores and a GPU with >= 3 GB free (no other job touched).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
RUN=$W/runs/$JOB; mkdir -p $RUN
# start only with >= 17 free cores of the container's CPU quota (30 s sample), re-check every 5 min
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
until G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=3072{print $1; exit}'); [ -n "$G" ]; do echo "$(date -u +%FT%TZ) no GPU with 2 GB free"; sleep 600; done
export CUDA_VISIBLE_DEVICES=$G; echo "GPU $G"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1
until [ -f $W/.gpu_py_c8 ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_c8)
rm -f $RUN/.copier_stop; ( while [ ! -f $RUN/.copier_stop ]; do cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
  --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --seed 0 \
  --envs 14 --steps 30000000 --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 \
  --experts $W/experts/e12,$W/experts/planner_f07 --d-exclude $W/experts/planner_f07 --act-only-mix 0.0535 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; touch $RUN/.copier_stop; exit $rc
