# Pilot: 2D hand keypoints on all 5 cameras of one take (CPU), plus annotated frames to check quality.
set -e
PY=$W/envhd/bin/python
$PY -c "import rtmlib" 2>/dev/null || UV_LINK_MODE=copy $W/uvbin/uv pip install --python $PY rtmlib onnxruntime
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01); O=$W/human/kp2d/$(basename "$T"); mkdir -p "$O" $OUT/vis
cd $CODE/human-hand/vision
for c in 1 2 3 4 5; do
  OMP_NUM_THREADS=8 $PY kp2d.py "$T/CAM_$c.mp4" "$O/CAM_$c.npz" --vis $OUT/vis --mode performance &
done; wait
ls -la "$O"; ls $OUT/vis | head
