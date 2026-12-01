ARGS="--algo sac --reward v0 --steps 200000 --eval-every 20000 --envs 4 --torch-threads 3 --piece TwinkleTwinkleLittleStar:0:8 --fingering ot --no-place --lead 0"
source $CODE/../jobs/_train_template.sh
