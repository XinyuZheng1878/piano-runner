# Read-only: counts per session, contents of the small sessions, frame counts of a few AVIs (no changes).
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
for s in 20261024 20261105 20261109 20261111; do echo "== $s mid $(find $D/$s -name '*.mid' | wc -l) avi $(find $D/$s -name 'CAM_*.avi' | wc -l) mp4 $(find $D/$s -name 'CAM_*.mp4' | wc -l) csv $(find $D/$s -name '*.csv' | wc -l) newest $(find $D/$s -type f -newermt '-30 min' | wc -l)"; ls $D/$s | head -8; done
for s in 20261112 20261119 20261123 20261125 20261126 20261203; do echo "== $s"; find $D/$s | head -15; done
$W/envhd/bin/python - <<'PY'
import cv2, glob
D="/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin"
for s in ("20261024","20261105","20261109","20261111"):
    for t in sorted(glob.glob(f"{D}/{s}/**/midi_C2MIDI_Pro.mid", recursive=True))[:2]:
        d=t.rsplit("/",1)[0]; out=[]
        for c in range(1,6):
            for ext in ("avi","mp4"):
                v=cv2.VideoCapture(f"{d}/CAM_{c}.{ext}")
                if v.isOpened(): out.append((c, int(v.get(7)), round(v.get(5),2), int(v.get(3)), int(v.get(4))))
        print(s, d.split("/")[-1], out)
PY
