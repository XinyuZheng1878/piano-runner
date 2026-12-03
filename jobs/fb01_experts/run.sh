# Record the 12 SAC specialists (latest checkpoints) in the FB views, 10 episodes each, with actions + score (clean / noise 0.1).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=1
PY=$W/env2/bin/python; D=$W/experts/e12; mkdir -p $D
for i in sp_470 sp_283 sp_29 sp_186 sp_321 sp_333 sp2_137 sp2_64 sp2_261 sp2_120 sp2_507 sp2_460; do c=${i#*_};
  ls -la $W/runs/$i/ckpt.zip
  $PY -W ignore controller-baseline/fb/record_expert.py --model $W/runs/$i/ckpt.zip --clips controller-baseline/out/clips.json \
    --clip $c --out $D/$c.npz --episodes 10 --noise 0.1 2>&1 | grep -v "fingering reward" > $D/$c.log &
done; wait
for f in $D/*.log; do echo "$f $(grep '"sigma": 0.0' $f | head -1)"; done
ls -la $D
