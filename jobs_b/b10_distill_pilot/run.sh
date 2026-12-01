# Distillation pilot: demos from the 6 pilot specialists (1M steps each), then one student by behaviour cloning.
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=2
PY=$W/env2/bin/python; D=$W/demos/pilot; mkdir -p $D
for i in 470 283 29 186 321 333; do
  $PY -W ignore controller-baseline/collect_demos.py --model $W/runs/sp_$i/ckpt.zip --clips controller-baseline/out/clips.json \
    --clip $i --out $D/$i.npz --episodes 20 --noise 0.2 2>&1 | grep -v "fingering reward" | tail -1 &
done; wait
cp $D/*.npz /dev/null 2>&1; ls -la $D
OMP_NUM_THREADS=16 $PY -W ignore controller-baseline/train_bc.py --demos $D --clips controller-baseline/out/clips.json \
  --out $W/runs/$JOB --min-f1 0.3 --epochs 60 --eval-every 10 --eval-unseen 10 --hidden 1024,1024,1024 2>&1 | grep -v "fingering reward"
cp $W/runs/$JOB/progress.csv $W/runs/$JOB/config.json $OUT/ 2>/dev/null
