PYENV=env
ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --clip 137 --steps 1000000 --eval-every 50000 --envs 6 --torch-threads 4 --utd 1"
source $CODE/../jobs/_train_template.sh
