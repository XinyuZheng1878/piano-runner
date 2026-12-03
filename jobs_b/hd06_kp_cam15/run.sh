# 2D hand keypoints for CAM_1 and CAM_5 of the pilot take (cams 1/3/5 are the calibrated ones). Model downloaded once first.
set -e
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01); O=$W/human/kp2d/$(basename "$T"); mkdir -p "$O" $OUT/vis
cd $CODE/human-hand/vision
$PY -c "from rtmlib import Wholebody; Wholebody(mode='performance', backend='onnxruntime', device='cpu')" 2>&1 | tail -2
for c in 1 5; do
  OMP_NUM_THREADS=24 $PY kp2d.py "$T/CAM_$c.mp4" "$O/CAM_$c.npz" --vis $OUT/vis --mode performance > $OUT/cam$c.log 2>&1 &
done; wait
tail -3 $OUT/cam1.log $OUT/cam5.log; ls -la "$O"
