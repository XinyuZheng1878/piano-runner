# Mozart K332 III (clip 261) with reward v3, 3M; compare with sp2_261_to5m (0.85 best @3M, 0.875 best @5M)
PYENV=env
ARGS="--algo sac --reward v3 --gamma 0.8 --finger-ahead --clips controller-baseline/out/clips.json --clip 261 --steps 3000000 --eval-every 50000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
