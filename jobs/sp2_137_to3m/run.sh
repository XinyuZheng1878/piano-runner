PYENV=env
RUNNAME=sp2_137
ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --clip 137 --steps 3000000 --eval-every 100000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
