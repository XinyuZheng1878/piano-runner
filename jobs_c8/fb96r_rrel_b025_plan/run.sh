# Resume of fb96_rrel_b025_plan after C8 (acpp) was stopped 2026-12-09 03:52Z: same code snapshot ($W/snap/fb96_rrel_b025_plan), same args/seed/eval set, --out = its run dir,
# so train_fb.py restarts from ckpt.pt if there is one (fb96 ran only ~40 min: likely none -> fresh start, old partial dir kept as .dead) (saved every 1M; replay buffer and Adam state are not checkpointed: the replay refills for 50k seed steps).
# progress.csv / eval_f1.csv / profile.csv are appended in the same run dir. GPU 0 as before; waits for >= 2 GB free on it and >= 17 free cores.
SNAP=$W/snap/fb96_rrel_b025_plan; [ -d $SNAP/controller-baseline ] || { echo "missing snapshot $SNAP"; exit 3; }; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
RUN=$W/runs/fb96_rrel_b025_plan; if [ -f $RUN/ckpt.pt ]; then ls -la $RUN/ckpt.pt; else echo "no checkpoint (died before 1M): restart from step 0 in a clean dir"; rm -rf $RUN.dead; mv $RUN $RUN.dead 2>/dev/null; mkdir -p $RUN; fi
tail -2 $RUN/progress.csv
HM=$(ls -d $W/human/shadow/2026*/ | sed 's#/$##' | paste -sd, -)
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
until [ "$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2048 ]; do echo "$(date -u +%FT%TZ) GPU 0 < 2 GB free"; sleep 300; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1
until [ -f $W/.gpu_py_c8 ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_c8)
rm -f $RUN/.copier_stop; ( while [ ! -f $RUN/.copier_stop ]; do cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
  --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --eval-seen 12 --seed 0 \
  --envs 14 --steps 30000000 --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 \
  --experts $W/experts/e12,$W/experts/planner_f06,$HM --d-exclude $W/experts/planner_f06 --human-balance 0.25 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; touch $RUN/.copier_stop; exit $rc
