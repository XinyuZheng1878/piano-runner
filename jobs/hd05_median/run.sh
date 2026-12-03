# Median frame per camera (hands vanish) for keyboard-based calibration, full resolution PNG; also for 2 other takes.
PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
mkdir -p $OUT/med
$PY - $D $OUT/med <<'PYEOF'
import sys, glob, os, cv2, numpy as np
D, O = sys.argv[1], sys.argv[2]
takes = [t for t in sorted(glob.glob(D + "/20261202/*/")) if "哈农_No.1_TIME_36S_BPM_100_TAKE_01" in t]
takes += sorted(glob.glob(D + "/20261202/*/"))[-1:] + sorted(glob.glob(D + "/20261024/PLAYER_02/*/"))[:1]
for ti, t in enumerate(takes):
    print(ti, t)
    for c in range(1, 6):
        f = (glob.glob(f"{t}/CAM_{c}.mp4") + glob.glob(f"{t}/CAM_{c}.avi"))[0]
        v = cv2.VideoCapture(f); n = int(v.get(7)); fr = []
        for i in np.linspace(0, n - 1, 60).astype(int):
            v.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, x = v.read()
            if ok: fr.append(x)
        m = np.median(np.stack(fr), 0).astype(np.uint8)
        cv2.imwrite(f"{O}/t{ti}_cam{c}.png", m)
PYEOF
ls -la $OUT/med
