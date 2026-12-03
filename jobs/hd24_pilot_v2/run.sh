# Pilot take, improved physics (per-note F1 0.987): replace the files in its sim folder; drop the old videos.
set -e
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(basename "$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01)")
O=$W/human/sim/20261202/$T; J=$(cd $CODE/../jobs/hd24_pilot_v2 && pwd)
cp $J/*.npz $J/scene.xml $J/play.py $J/summary.json "$O"/
cp $CODE/human-hand/recon/DATA_README.md "$O"/README.md
rm -f "$O"/sim_cam3.mp4 "$O"/side_by_side.mp4 "$O"/看视频.ipynb "$O"/overlay_cam3.jpg
ls -la "$O"
