ARGS="--algo sac --cats single --steps 150000 --eval-every 10000 --envs 6 --finger-ahead --reward v2 --overfit 20 --torch-threads 8"
source $CODE/../jobs/_train_template.sh
