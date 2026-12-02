PYENV=env
ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --clip 507 --rand-start 6 --steps 1500000 --eval-every 50000 --envs 6 --torch-threads 3"
source $CODE/../jobs/_train_template.sh
