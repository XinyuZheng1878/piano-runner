ARGS="--algo sac --reward v0 --finger-ahead --clips controller-baseline/out/clips.json --steps 300000 --eval-every 25000 --envs 6 --torch-threads 4 --clip 470"
source $CODE/../jobs/_train_template.sh
