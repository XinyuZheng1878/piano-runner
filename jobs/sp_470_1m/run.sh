PYENV=env
RUNNAME=sp_470
ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --clip 470 --steps 1000000 --eval-every 50000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
