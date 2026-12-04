# Human-hand sim data for every 20261202 take on machine a, v3.1 fitting (hand restarted on its first seen frame; no crash when wrist/knuckles unseen; IK restart / finger re-solve / pressing fingertips first / pianist joint ranges / playing fingers kept in depenetrate). Cap 16 threads: 14 single-thread workers. Rewrites every take.
# Output per take: $W/human/sim/20261202/<take>/ (sim_data.npz, scene.xml, play.py, shadow.npz, summary.json); shadow copies in $W/human/shadow/20261202/.
PY=$W/env2/bin/python
export PYTHONPATH=$CODE/omnipiano-setup:$CODE/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs:$W/hdextra OMP_NUM_THREADS=1
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; K=$W/human/kp; S=$W/human/sim
$PY -V; $W/envhd/bin/python -V; $PY -c "import mujoco" 2>&1 | tail -1
SP=$($W/envhd/bin/python -c "import cv2,os;print(os.path.dirname(os.path.dirname(cv2.__file__)))"); mkdir -p $W/hdextra; for p in $SP/cv2 $SP/opencv_python*.libs $SP/opencv_python_headless*.libs; do [ -e "$p" ] && ln -sfn "$p" $W/hdextra/; done; ls $W/hdextra
for m in numpy scipy cv2 mujoco pretty_midi dm_control seg_env; do $PY -c "import $m" 2>/dev/null && echo "ok $m" || echo "MISSING $m"; done
for m in pretty_midi scipy; do $PY -c "import $m" 2>/dev/null || $PY -m pip install -q --target $W/hdextra $m 2>&1 | tail -2; done
$PY -c "import pretty_midi, scipy, cv2, mujoco" 2>/dev/null || { echo "env2 incomplete, trying envhd"; PY=$W/envhd/bin/python; $W/envhd/bin/python -c "import mujoco, dm_control" 2>&1 | tail -1; }
$PY -c "import pretty_midi, scipy, cv2, mujoco" || exit 3; echo "using $PY"
cd $CODE/human-hand/recon
( while true; do sleep 300; { find $S/20261202 -name sim_data.npz | wc -l; grep -l '"status": "failed"\|"status": "timeout"' $S/20261202/*/summary.json 2>/dev/null | wc -l; uptime; } > $OUT/progress.txt; done ) & P=$!
$PY -W ignore batch.py --data $D --kp $K --out $S --session 20261202 --workers 14 --timeout 5400 > $OUT/batch.log 2>&1
kill $P; tail -3 $OUT/batch.log
mkdir -p $W/human/shadow/20261202 $W/human/shadow/20261202_有误
for f in $S/20261202/*/shadow.npz; do cp -f "$f" "$W/human/shadow/20261202/$(basename "$(dirname "$f")").npz"; done
for f in $S/20261202/有误/*/shadow.npz; do cp -f "$f" "$W/human/shadow/20261202_有误/$(basename "$(dirname "$f")").npz"; done
cp -f $S/20261202_summary.csv $OUT/ 2>/dev/null
$PY - "$W" <<'PY' > $OUT/accuracy.txt
import glob, json, numpy as np, os, sys
S = sys.argv[1] + "/human/sim/20261202"; rows = []
for f in sorted(glob.glob(S + "/**/summary.json", recursive=True)):
    s = json.load(open(f)); rows.append((os.path.relpath(os.path.dirname(f), S), s.get("status", "ok"), s.get("per_note_f1_physical"), s.get("per_note_f1_kinematic"), s.get("reason", "")))
ok = [r for r in rows if r[2] is not None]; f1 = np.array([r[2] for r in ok])
grp = lambda r: "有误" if r[0].startswith("有误/") else "clean"
for g in ("clean", "有误"):
    x = np.array([r[2] for r in ok if grp(r) == g]); print(g, len(x), "median %.3f mean %.3f >=0.95 %d <0.9 %d" % (np.median(x), x.mean(), (x >= .95).sum(), (x < .9).sum()))
print(f"takes {len(rows)} with result {len(ok)}  per-note F1 physical median {np.median(f1):.3f} mean {f1.mean():.3f} >=0.95: {(f1>=0.95).sum()}  <0.9: {(f1<0.9).sum()}")
for r in sorted(rows, key=lambda r: (r[2] is not None, r[2] or 0))[:40]: print(*r, sep="\t")
PY
cat $OUT/accuracy.txt | head -45
$PY - "$S/20261202" > $OUT/per_take.tsv <<'PY'
import glob, json, os, sys
for f in sorted(glob.glob(sys.argv[1] + "/**/replay.json", recursive=True)):
    r = json.load(open(f)); k = r["per_note_f1"]["kinematic"]; p = r["per_note_f1"]["physical"]
    print(os.path.basename(os.path.dirname(f)), r["frames"], k["notes"], *(round(x, 3) for x in (k["f1"], p["precision"], p["recall"], p["f1"])), sep="\t")
PY
ls $W/human/shadow/20261202 | wc -l; ls $W/human/shadow/20261202_有误 | wc -l
