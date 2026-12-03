# Human data, part 2: metadata files, video format, sample frames. Makes $W/envhd (opencv, borrows env2 via .pth).
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
if [ ! -f $W/envhd/OK ]; then
  rm -rf $W/envhd; $W/uvbin/uv venv --python $W/env2/bin/python $W/envhd
  SP=$($W/envhd/bin/python -c "import site; print(site.getsitepackages()[0])"); echo "$W/env2/lib/python3.10/site-packages" > $SP/zz_env2.pth
  UV_LINK_MODE=copy $W/uvbin/uv pip install --python $W/envhd/bin/python opencv-python-headless && touch $W/envhd/OK
fi
PY=$W/envhd/bin/python
T=$(ls -d $D/20261202/*/ | grep 哈农_No.1 | head -1); echo "TAKE $T"
echo "=== meta.json"; cat "$T/meta.json" | head -c 7000; echo
C=$(ls -d "$T"/cap_backup/*/ | head -1)
echo "=== Scenes.json"; cat "$C"/Scenes.json; echo
echo "=== .cal"; cat "$C"/*.cal | head -c 2000; echo
echo "=== .cap"; cat "$T"/cap_backup/*.cap | head -c 800; echo
echo "=== csv head"; head -3 "$T"/*.csv | cut -c1-300; echo "cols: $(sed -n 4p "$T"/*.csv | tr ',' '\n' | grep -c X)"; wc -l "$T"/*.csv
echo "=== old take meta?"; ls "$D/20261024/PLAYER_01/" | head -3
mkdir -p $OUT/frames
$PY - "$T" "$OUT/frames" <<'PYEOF'
import sys, cv2, glob, os, json
T, O = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(T + "/CAM_*.mp4")):
    v = cv2.VideoCapture(f)
    print(os.path.basename(f), "w,h,fps,n", v.get(3), v.get(4), round(v.get(5), 3), v.get(7))
    v.set(cv2.CAP_PROP_POS_FRAMES, 600); ok, fr = v.read()
    if ok:
        s = 800 / fr.shape[1]; cv2.imwrite(f"{O}/{os.path.basename(f)[:-4]}.jpg", cv2.resize(fr, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 80])
old = sorted(glob.glob("/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261024/PLAYER_01/*/CAM_1.avi"))[0]
v = cv2.VideoCapture(old); print("old avi w,h,fps,n", v.get(3), v.get(4), v.get(5), v.get(7))
PYEOF
ls -la $OUT/frames
echo "=== takes per date"; for d in $D/*/; do echo "$d $(find $d -name 'midi*.mid' | wc -l) takes"; done
echo "=== total video hours (from names)"; find $D -name "midi*.mid" | wc -l
