# 20261112 and 20261123: hd57's calibration gate stopped them on bright_ok 0.88 / 0.896, but the overlays fit the keyboard
# (the player's hands and arms cover white keys in the median frame). Gate is now dark_ok >= 0.95, bright_ok >= 0.85.
# Use hd57's calibration and convert. 14 single-thread workers (hd cap on A: 16).
PY=$W/env2/bin/python
export PYTHONPATH=$CODE/omnipiano-setup:$CODE/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs:$W/hdextra OMP_NUM_THREADS=1
$PY -c "import pretty_midi, scipy, cv2, mujoco" 2>/dev/null || PY=$W/envhd/bin/python
$PY -c "import pretty_midi, scipy, cv2, mujoco" || exit 3; echo "using $PY"
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; K=$W/human/kp; S=$W/human/sim
cd $CODE/human-hand/recon

# wait for hd57 (same 14-worker slot; jobs on A run at the same time otherwise)
while grep -q '^running' $OUT/../hd57_rest6/status 2>/dev/null; do sleep 60; done
C=$CODE/human-hand/calib; H=$OUT/../hd57_rest6/calib
for SES in 20261112 20261123; do cp $H/$SES.json $C/sessions/$SES.json || exit 4; done
for SES in 20261112 20261123; do
echo "== $SES"
( while true; do sleep 300; { find $S/$SES -name sim_data.npz | wc -l; uptime; } > $OUT/progress.txt; done ) & P=$!
$PY -W ignore batch.py --data $D --kp $K --out $S --session $SES --workers 14 --timeout 5400 > $OUT/batch_$SES.log 2>&1
kill $P; tail -3 $OUT/batch_$SES.log
cp -f $S/${SES}_summary.csv $OUT/ 2>/dev/null
mkdir -p $W/human/shadow/$SES $W/human/shadow/${SES}_有误
$PY - "$S/$SES" "$W/human/shadow" "$SES" <<'PY' > $OUT/accuracy_$SES.txt
import glob, json, os, shutil, sys, numpy as np
S, SH, ses = sys.argv[1:]; rows = []
for f in sorted(glob.glob(S + "/**/summary.json", recursive=True)):
    d = os.path.dirname(f); rel = os.path.relpath(d, S); s = json.load(open(f))
    rows.append((rel, s.get("status", "ok"), s.get("per_note_f1_physical"), s.get("reason", "")))
    sh = os.path.join(d, "shadow.npz")
    if os.path.exists(sh):
        bad = "有误" in rel.split("/"); name = rel.replace("有误/", "").replace("/", "__")
        shutil.copy(sh, os.path.join(SH, ses + ("_有误" if bad else ""), name + ".npz"))
ok = [r for r in rows if r[2] is not None]; f1 = np.array([r[2] for r in ok]) if ok else np.zeros(1)
print(f"takes {len(rows)} with result {len(ok)}  per-note F1 physical median {np.median(f1):.3f} mean {f1.mean():.3f} >=0.95: {(f1>=0.95).sum()}  <0.9: {(f1<0.9).sum()}")
for r in sorted(rows, key=lambda r: (r[2] is not None, r[2] or 0))[:30]: print(*r, sep="\t")
PY
cat $OUT/accuracy_$SES.txt; ls $W/human/shadow/$SES | wc -l
$PY - "$S/$SES" > $OUT/sync_$SES.tsv <<'PY'
import glob, json, os, sys
for f in sorted(glob.glob(sys.argv[1] + "/**/sync.json", recursive=True)):
    s = json.load(open(f)); print(os.path.relpath(os.path.dirname(f), sys.argv[1]), round(s["t0"], 3), round(s["fps"], 3), s["offsets"], round(s["tip_key_mm"], 1), round(s.get("tip_key_mm_fps_guess", 0), 1), s.get("wav_s"), sep="\t")
PY
$PY session_readme.py $S $SES --shadow_root $W/human/shadow; cp $S/$SES/README.md $OUT/README_$SES.md
done
