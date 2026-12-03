# Read-only look at the human data: newer take layout, calibration, CSV columns, video format, MIDI.
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
PY=$W/env2/bin/python
echo "=== dates"; ls $D; for d in $D/*/; do echo "$d: $(find $d -mindepth 1 -maxdepth 2 -type d | wc -l) dirs"; done
echo "=== 20261202 take"; T=$(ls -d $D/20261202/*/ | head -1); echo $T; ls -laR "$T" | head -60
echo "=== any calib / json / yaml / npz / txt anywhere"; find $D \( -iname "*calib*" -o -iname "*.json" -o -iname "*.yaml" -o -iname "*.yml" -o -iname "*.npz" -o -iname "*.npy" -o -iname "*.txt" -o -iname "*.xml" -o -iname "*.toml" \) | head -30
ls /inspire/hdd/global_user/xuguangjun-253208580299/data/PianoLWM_dataset* | head -20
echo "=== CSV header"; F=$(find $D/20261024 -name "*.csv" | head -1); sed -n 1,12p "$F" | cut -c1-700
echo "=== video"; V=$(find $D/20261024 -name "CAM_1.avi" | head -1)
for x in ffprobe $W/env2/bin/ffprobe; do command -v $x; done
$PY - "$V" "$F" <<'PYEOF'
import sys, cv2, numpy as np
v = cv2.VideoCapture(sys.argv[1]); print("cv2", cv2.__version__, "w,h,fps,n", v.get(3), v.get(4), v.get(5), v.get(7), "fourcc", int(v.get(6)).to_bytes(4,'little'))
ok, fr = v.read(); print("frame", ok, None if not ok else fr.shape)
if ok: cv2.imwrite("/tmp/hd01_cam1.jpg", fr)
PYEOF
$PY - "$(dirname "$V")" <<'PYEOF'
import sys, glob, os
d = sys.argv[1]
try:
    import pretty_midi
    m = pretty_midi.PrettyMIDI(glob.glob(d + "/*.mid")[0])
    for ins in m.instruments: print("inst", ins.name, len(ins.notes), ins.notes[:3])
    print("end", m.get_end_time(), "ctrl", [(c.number, c.time) for i in m.instruments for c in i.control_changes][:5])
except Exception as e: print("midi err", e)
PYEOF
mkdir -p $OUT/frames; for c in 1 2 3 4 5; do $PY -c "
import cv2,sys; v=cv2.VideoCapture(sys.argv[1]); v.set(1, 300); ok,f=v.read(); ok and cv2.imwrite(sys.argv[2], cv2.resize(f,(640,int(640*f.shape[0]/f.shape[1]))))" "$(dirname "$V")/CAM_$c.avi" $OUT/frames/cam$c.jpg; done; ls -la $OUT/frames
