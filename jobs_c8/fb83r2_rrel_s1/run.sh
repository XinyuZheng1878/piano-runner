# Resume of fb83_rrel_s1 after C8 (acpp) was reclaimed ~06:50Z 2026-12-10: the old job dir (fb83r_rrel_s1) keeps a stale pid in the runner state, so it will not restart.
# Same code snapshot ($W/snap/fb83_rrel_s1), args, seed, eval set; --out = its run dir, so train_fb.py restarts from ckpt.pt (replay refills for 50k seed steps).
# Waits 0 s (staggered start), then for >= 17 free cores and any GPU with >= 3 GB free.
SNAP=$W/snap/fb83_rrel_s1; [ -d $SNAP/controller-baseline ] || { echo "missing snapshot $SNAP"; exit 3; }; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
RUN=$W/runs/fb83_rrel_s1; ls -la $RUN/ckpt.pt || { echo "no checkpoint in $RUN"; exit 3; }
tail -2 $RUN/progress.csv
HM=$(ls -d $W/human/shadow/2026*/ | sed 's#/$##' | paste -sd, -)
sleep 0
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
until G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=3072{print $1; exit}'); [ -n "$G" ]; do echo "$(date -u +%FT%TZ) no GPU with 2 GB free"; sleep 600; done
export CUDA_VISIBLE_DEVICES=$G; echo "GPU $G"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1
until [ -f $W/.gpu_py_c8 ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_c8)
rm -f $RUN/.copier_stop; ( while [ ! -f $RUN/.copier_stop ]; do cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
  --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --seed 1 \
  --envs 14 --steps 30000000 --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 --experts $W/experts/e12,$HM --human-balance 0.5 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; touch $RUN/.copier_stop; exit $rc
