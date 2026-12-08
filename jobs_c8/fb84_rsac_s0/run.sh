# R-sac seed 0: pair of fb82_rrel_s0 without the human takes (SAC experts only, same --disc-relative D, same seed/args/eval set)
# Moved from fbg82_rsac_s0 (G/H reclaimed by the platform, user approved moving to C8 and stopping fb43/fb44). Starts after fb82_rrel_s0 (09:13:11Z); compare at equal steps.
# PLAN.md (fb_discuss): R-rel vs R-sac pairs, same code / hyperparams / 40-piece eval set (out/eval_clips.json), 30M steps.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
RUN=$W/runs/$JOB; mkdir -p $RUN
HM=$(ls -d $W/human/shadow/2026*/ | sed 's#/$##' | paste -sd, -)
# start only with >= 17 free cores of the container's CPU quota (30 s sample), re-check every 5 min
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1
until [ -f $W/.gpu_py_c8 ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_c8)
( while true; do cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
  --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --seed 0 \
  --envs 14 --steps 30000000 --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 --experts $W/experts/e12 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; kill $COPIER; exit $rc
