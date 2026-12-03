# Pilot take: add the standalone scene + player so the folder opens with only mujoco installed.
set -e
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(basename "$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01)")
O=$W/human/sim/20261202/$T; J=$(cd $CODE/../jobs/hd21_pilot_scene && pwd)
cp $J/scene.xml $J/sim_data.npz $J/play.py "$O"/; cp $CODE/human-hand/recon/DATA_README.md "$O"/README.md; cp $CODE/human-hand/recon/DATA_README.md $W/human/sim/README.md
ls -la "$O"
