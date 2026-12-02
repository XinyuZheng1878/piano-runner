# GPT review follow-up on clip 137 (La Campanella), compare with sp2_137 at equal steps (0.17 @300k, 0.38 @1M): reward v0, gamma 0.99
PYENV=env2
ARGS="--algo sac --reward v0 --gamma 0.99 --finger-ahead --clips controller-baseline/out/clips.json --clip 137 --steps 1000000 --eval-every 50000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
