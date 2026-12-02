# Distillation from 12 specialists (1M steps each), 40 episodes per clip.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=2
PY=$W/env2/bin/python; D=$W/demos/d12; mkdir -p $D
for i in sp_470 sp_283 sp_29 sp_186 sp_321 sp_333 sp2_137 sp2_64 sp2_261 sp2_120 sp2_507 sp2_460; do c=${i#*_};
  $PY -W ignore controller-baseline/collect_demos.py --model $W/runs/$i/ckpt.zip --clips controller-baseline/out/clips.json \
    --clip $c --out $D/$c.npz --episodes 40 --noise 0.2 2>&1 | grep -v "fingering reward" | tail -1 &
done; wait
cp $D/*.npz /dev/null 2>&1; ls -la $D
OMP_NUM_THREADS=16 $PY -W ignore controller-baseline/train_bc.py --demos $D --clips controller-baseline/out/clips.json \
  --out $W/runs/$JOB --min-f1 0.3 --epochs 60 --eval-every 10 --eval-unseen 10 --hidden 1024,1024,1024 2>&1 | grep -v "fingering reward"
cp $W/runs/$JOB/progress.csv $W/runs/$JOB/config.json $OUT/ 2>/dev/null
