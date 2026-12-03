# Put the pilot take's simulation video next to the other human-data outputs on the shared disk.
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(basename "$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01)")
O=$W/human/sim/20261202/$T; mkdir -p "$O"
J=$(cd $CODE/../jobs/hd18_pilot_sim && pwd)
cp $J/sim_cam3.mp4 $J/overlay_cam3.jpg "$O"/; ls -la "$O"; echo "REAL: $D/$T"; ls "$D/$T"
