PYENV=env
RUNNAME=sp2_261
ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --clip 261 --steps 5000000 --eval-every 100000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
