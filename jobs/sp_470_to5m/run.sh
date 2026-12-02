PYENV=env
RUNNAME=sp_470
ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --clip 470 --steps 5000000 --eval-every 100000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
