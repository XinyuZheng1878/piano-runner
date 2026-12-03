# Continue v3_137 (La Campanella, reward v3; killed at 900k on B with F1 0.38) to 3M; compare with sp2_137_to3m (0.54 @3M)
PYENV=env
RUNNAME=v3_137
ARGS="--algo sac --reward v3 --gamma 0.8 --finger-ahead --clips controller-baseline/out/clips.json --clip 137 --steps 3000000 --eval-every 50000 --envs 6 --torch-threads 4"
source $CODE/../jobs/_train_template.sh
