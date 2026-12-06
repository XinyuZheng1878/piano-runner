# One frame per camera for the first take of each new session (to see camera layout; for calibration). Read-only on data.
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
$W/envhd/bin/python - "$D" "$OUT" <<'PY'
import cv2, glob, os, sys
D, OUT = sys.argv[1:]
for s in ("20261024","20261105","20261109","20261111","20261112"):
    ts = sorted(glob.glob(f"{D}/{s}/**/midi_C2MIDI_Pro.mid", recursive=True))
    for t in ts[:1] + ts[-1:]:
        d = os.path.dirname(t); tag = "first" if t == ts[0] else "last"
        for c in range(1, 6):
            v = cv2.VideoCapture(f"{d}/CAM_{c}.avi"); v.set(1, 200); ok, f = v.read()
            if ok: cv2.imwrite(f"{OUT}/{s}_{tag}_CAM_{c}.jpg", cv2.resize(f, (480, 360)), [cv2.IMWRITE_JPEG_QUALITY, 70])
        print(s, tag, d.replace(D, ""))
PY
ls $OUT
