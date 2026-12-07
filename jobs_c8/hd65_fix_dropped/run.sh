# Takes where the per-take camera check dropped 2 of 3 cameras were skipped ("fewer than 2 cameras") and lost their
# result; batch.py now keeps the session calibration then.  Redo exactly those takes (and list every non-ok take),
# holding the auto driver's lock so the 20-min cycle does not run meanwhile.
PY=$W/env2/bin/python
export PYTHONPATH=$CODE/omnipiano-setup:$CODE/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs:$W/hdextra OMP_NUM_THREADS=1
$PY -c "import pretty_midi, scipy, cv2, mujoco" 2>/dev/null || PY=$W/envhd/bin/python
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; K=$W/human/kp; S=$W/human/sim; SH=$W/human/shadow
CD=$W/human/calib_sessions; R=$W/human/auto_report; H=$CODE/human-hand; L=$W/human/take_check/hd65.txt
exec 9>$R/driver.lock; flock 9
{
echo "non-ok takes before:"
$PY - $S <<'P'
import glob, json, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "2026*", "**", "summary.json"), recursive=True)):
    s = json.load(open(f))
    if s.get("status", "ok") != "ok": print(os.path.relpath(os.path.dirname(f), sys.argv[1]), s.get("status"), s.get("reason", ""))
P
TMP=$W/human/take_check/hd65_calib; rm -rf $TMP; mkdir -p $TMP
for s in $(ls $CD | grep -E '^20[0-9]{6}\.takes\.json$' | sed 's/.takes.json//'); do
  n=$($PY - $S $CD $TMP $s <<'P'
import json, os, sys
S, CD, TMP, s = sys.argv[1:]
t = json.load(open(f"{CD}/{s}.takes.json")); keep = {}
for k, v in t["takes"].items():
    p = os.path.join(S, k, "summary.json")
    if os.path.exists(p) and "fewer than 2" in json.load(open(p)).get("reason", ""): keep[k] = v
t["takes"] = keep; json.dump(t, open(f"{TMP}/{s}.takes.json", "w"), ensure_ascii=False)
os.system(f"cp {CD}/{s}.json {TMP}/"); print(len(keep))
P
)
  echo "$s redo $n"; [ "$n" = 0 ] && continue
  (cd $H/recon && taskset -c 112-127 $PY -W ignore batch.py --data $D --kp $K --out $S --session $s --workers 14 --timeout 5400 --only-missing --redo_overrides --calib_dir $TMP) > $W/human/take_check/hd65_batch_$s.log 2>&1
  tail -1 $W/human/take_check/hd65_batch_$s.log
  (cd $H/auto && $PY -c "import driver as d; d._mirror('$S', '$SH', '$s'); d.rebuild_csv('$S', '$s')")
  (cd $H/recon && $PY session_readme.py $S $s --shadow_root $SH --data $D) > /dev/null && sed -n 3,4p $S/$s/README.md
done
echo "non-ok takes after:"
$PY - $S <<'P'
import glob, json, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "2026*", "**", "summary.json"), recursive=True)):
    s = json.load(open(f))
    if s.get("status", "ok") != "ok": print(os.path.relpath(os.path.dirname(f), sys.argv[1]), s.get("status"), s.get("reason", ""))
P
echo "medians:"; for s in $(ls $S | grep -E '^20[0-9]{6}$'); do echo "$s $(sed -n 3,4p $S/$s/README.md | tr '\n' ' ')"; done
} > $L 2>&1
cp $L $OUT/result.txt
