# Real CAM_3 video of the pilot take (for a side-by-side with the simulation; private repo, internal use only).
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01); ls -la "$T"
mkdir -p $OUT/v
$W/envhd/bin/python - "$T/CAM_3.mp4" $OUT/v/CAM_3.mp4 <<'PY'
import cv2, sys
v = cv2.VideoCapture(sys.argv[1]); fps = v.get(5); w, h = int(v.get(3)), int(v.get(4)); print(fps, w, h, v.get(7))
o = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
while True:
    ok, f = v.read()
    if not ok: break
    o.write(f)
o.release()
PY
ls -la $OUT/v
