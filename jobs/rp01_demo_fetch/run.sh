# Weekly report demo (main branch): fetch one clean take, small video copy only. Read-only on data.
T=莫扎特K330_TIME_30S_TAKE_02
S=$W/human/sim/20261202/$T; D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202/$T
ls -la "$D" "$S"; which ffmpeg
for f in sim_data.npz scene.xml shadow.npz summary.json replay.json; do cp "$S/$f" $OUT/ 2>/dev/null; done
cp $W/human/shadow/20261202/$T.npz $OUT/shadow_fb.npz 2>/dev/null
cp "$D"/meta.json "$D"/*.mid $OUT/ 2>/dev/null
for c in CAM_1 CAM_3 CAM_5; do
$W/envhd/bin/python - "$D/$c.mp4" "$OUT/${c}_small.mp4" <<'P'
import cv2, sys
cap = cv2.VideoCapture(sys.argv[1]); fps = cap.get(cv2.CAP_PROP_FPS) or 30
w0, h0 = cap.get(3), cap.get(4); w = 640; h = int(round(h0 * w / w0 / 2) * 2)
out = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)); n = 0
while True:
    ok, f = cap.read()
    if not ok: break
    out.write(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)); n += 1
out.release(); print(sys.argv[1], "frames", n, "fps", fps, "size", w0, h0)
P
done
for a in "$D"/*.wav "$D"/*.flac; do [ -f "$a" ] && { if which ffmpeg >/dev/null; then ffmpeg -v error -y -i "$a" -ac 1 -b:a 96k $OUT/audio.m4a; else cp "$a" $OUT/; fi; }; done
du -sh $OUT/*
