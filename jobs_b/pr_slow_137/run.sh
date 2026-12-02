# Slow practice: same clip at 2x, 1.5x, 1.2x slower, then full speed; one network throughout. Eval is always at full speed.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
RUN=$W/runs/$JOB; mkdir -p $RUN; PY=$W/env2/bin/python
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs
( while true; do cp -f $RUN/progress.csv $RUN/config.json $OUT/ 2>/dev/null; sleep 60; done ) & COPIER=$!
for st in 2.0:300000 1.5:600000 1.2:900000 1.0:1500000; do
  echo "== stretch ${st%%:*} until ${st#*:} steps"
  OMP_NUM_THREADS=1 $PY -W ignore controller-baseline/train_ppo.py --out $RUN --algo sac --reward v0 --finger-ahead \
    --clips controller-baseline/out/clips.json --clip 137 --stretch ${st%%:*} --steps ${st#*:} --eval-every 50000 --envs 6 --torch-threads 3 2>&1 \
    | grep --line-buffered -v 'fingering reward' || { kill $COPIER; exit 1; }
done
cp -f $RUN/progress.csv $RUN/config.json $OUT/; kill $COPIER
