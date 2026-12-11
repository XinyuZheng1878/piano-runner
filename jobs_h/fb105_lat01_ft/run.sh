# Latency-robust fine-tune of R-sac (main 2026-12-11, after fbr01: 1 step of obs latency drops fb84 0.43 -> 0.15). Starts from fb84_rsac_s0's
# current ckpt.pt (copied once into a new run dir, kept as init_ckpt.pt for the paired read) and trains 5M more steps with the R-sac args unchanged
# plus --keys-onoff (key block = on/off, as MIDI gives) and --obs-delay-max 1 (policy obs 0 or 1 control step old, drawn per episode). Eval in training stays undelayed.
# Every saved ckpt is also kept as ckpt_<steps>.pt for the robustness read at +1M/+3M/+5M. Current code snapshot. GPU 0 of h; waits for >= 2 GB free on it and >= 17 free cores.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
RUN=$W/runs/fb105_lat01_ft; mkdir -p $RUN
free_cores(){ [ -f /sys/fs/cgroup/cpu.max ] && [ -f /sys/fs/cgroup/cpu.stat ] || { echo 999; return; }; q=$(awk '{print ($1=="max")?999:$1/$2}' /sys/fs/cgroup/cpu.max); u0=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); sleep 30; u1=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat); awk -v q=$q -v a=$u0 -v b=$u1 'BEGIN{printf "%.1f", q-(b-a)/30e6}'; }
until f=$(free_cores); echo "$(date -u +%FT%TZ) free cores $f" | tee -a $OUT/cpu_check.txt; awk -v f=$f 'BEGIN{exit !(f>=17)}'; do sleep 300; done
until [ "$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2048 ]; do echo "$(date -u +%FT%TZ) GPU 0 < 2 GB free"; sleep 300; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > $OUT/gpus_at_start.txt 2>&1
until [ -f $W/.gpu_py_h ]; do echo "waiting for GPU python"; sleep 60; done; PY=$(cat $W/.gpu_py_h)
if [ ! -f $RUN/init_ckpt.pt ]; then   # copy fb84's checkpoint once; retry if the copy is torn by a concurrent save
  for i in 1 2 3 4 5; do cp $W/runs/fb84_rsac_s0/ckpt.pt $RUN/init_ckpt.tmp && $PY -c "import torch; torch.load('$RUN/init_ckpt.tmp', map_location='cpu', weights_only=False)" && break; sleep 60; done
  mv $RUN/init_ckpt.tmp $RUN/init_ckpt.pt && cp $RUN/init_ckpt.pt $RUN/ckpt.pt || { echo "no fb84 checkpoint"; exit 3; }
fi
S0=$($PY -c "import torch; print(torch.load('$RUN/init_ckpt.pt', map_location='cpu', weights_only=False)['steps'])"); STEPS=$((S0 + 5000000)); echo "init steps $S0 -> $STEPS" | tee $OUT/init_steps.txt
rm -f $RUN/.copier_stop; ( last=""; while [ ! -f $RUN/.copier_stop ]; do cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null
  m=$(stat -c %Y $RUN/ckpt.pt 2>/dev/null); if [ -n "$m" ] && [ "$m" != "$last" ]; then sleep 20; s=$($PY -c "import torch; print(torch.load('$RUN/ckpt.pt', map_location='cpu', weights_only=False)['steps'])" 2>/dev/null) && [ -n "$s" ] && cp -n $RUN/ckpt.pt $RUN/ckpt_$s.pt; last=$m; fi
  sleep 60; done ) & COPIER=$!
$PY -W ignore -c "import sys, runpy, torch; torch.backends.python_native.disable_operations('bmm'); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" controller-baseline/fb/train_fb.py --clips controller-baseline/out/clips.json --out $RUN \
  --eval-clips controller-baseline/out/eval_clips.json --eval-envs 14 --seed 0 \
  --envs 14 --steps $STEPS --device cuda --torch-threads 3 --disc-kin --disc-relative --reg 0.01 --aux 0 --experts $W/experts/e12 \
  --keys-onoff --obs-delay-max 1 2>&1 | grep --line-buffered -v 'fingering reward'
rc=${PIPESTATUS[0]}; cp -f $RUN/progress.csv $RUN/config.json $RUN/profile.csv $RUN/eval_f1.csv $RUN/experts.json $OUT/ 2>/dev/null; touch $RUN/.copier_stop; exit $rc
