# Pilot take as simulation data on the shared disk (same layout the batch will use for every take).
set -e
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(basename "$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01)")
O=$W/human/sim/20261202/$T; mkdir -p "$O"; J=$(cd $CODE/../jobs/hd20_pilot_simdata && pwd)
cp $J/*.npz $J/summary.json "$O"/; cp $CODE/human-hand/recon/DATA_README.md "$O"/README.md
cp $CODE/human-hand/recon/DATA_README.md $W/human/sim/README.md
ls -la "$O"
