ARGS="--algo sac --reward v0 --steps 200000 --eval-every 20000 --envs 4 --torch-threads 3 --clips controller-baseline/out/clips.json --clip 470 --fingering ot"
source $CODE/../jobs/_train_template.sh
