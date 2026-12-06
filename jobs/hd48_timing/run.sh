# Read-only: timing clues for sessions without meta.json (MIDI start/end, camera frame counts and fps headers, CSV header/rows).
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
$W/envhd/bin/python - "$D" "$OUT" <<'PY'
import glob, os, sys, cv2, shutil
D, OUT = sys.argv[1:]
sys.path.insert(0, os.environ["W"] + "/hdextra")
import mido
for s in ("20261024", "20261105", "20261109", "20261111", "20261202"):
    ts = sorted(glob.glob(f"{D}/{s}/**/midi_C2MIDI_Pro.mid", recursive=True))
    for i, t in enumerate(ts[:: max(1, len(ts) // 6)][:6]):
        d = os.path.dirname(t); m = mido.MidiFile(t); tr = m.tracks[0]
        ab = 0; first = None; last = None; tempo = 500000
        for msg in tr:
            ab += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                first = ab if first is None else first; last = ab
        sec = lambda k: mido.tick2second(k, m.ticks_per_beat, tempo)
        cams = []
        for c in range(1, 6):
            for ext in ("avi", "mp4"):
                v = cv2.VideoCapture(f"{d}/CAM_{c}.{ext}")
                if v.isOpened(): cams.append(int(v.get(7)))
        csv = glob.glob(d + "/*.csv"); rows = sum(1 for _ in open(csv[0], errors="ignore")) if csv else 0
        wav = glob.glob(d + "/*.wav"); wl = os.path.getsize(wav[0]) if wav else 0
        print(s, os.path.relpath(d, D + "/" + s)[:40], "midi len %.3f first %.3f last %.3f" % (m.length, sec(first), sec(last)), "frames", cams, "csv rows", rows, "wav bytes", wl, flush=True)
        if i == 0:
            shutil.copy(t, f"{OUT}/{s}.mid")
            if csv:
                with open(csv[0], errors="ignore") as f: head = [next(f) for _ in range(4)]
                print("  csv head:", [h[:200] for h in head])
PY
