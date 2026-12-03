# Pilot take: browser-playable sim video, real|sim side-by-side, and a notebook to play them in Jupyter.
set -e
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(basename "$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01)")
O=$W/human/sim/20261202/$T; mkdir -p "$O"; J=$(cd $CODE/../jobs/hd19_pilot_view && pwd)
cp $J/sim_cam3.mp4 $J/看视频.ipynb "$O"/
$W/uvbin/uv pip install --python $W/envhd/bin/python imageio-ffmpeg 2>&1 | tail -1
FF=$($W/envhd/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
# CAM_3 frame i+1 matches sim frame i (camera offset 1 frame)
$FF -v error -y -i "$D/$T/CAM_3.mp4" -i "$O/sim_cam3.mp4" -filter_complex "[0:v]trim=start_frame=1,setpts=PTS-STARTPTS,scale=640:480[a];[1:v]scale=640:480[b];[a][b]hstack=inputs=2" -c:v libx264 -pix_fmt yuv420p -crf 22 -movflags +faststart -shortest "$O/side_by_side.mp4"
ls -la "$O"
