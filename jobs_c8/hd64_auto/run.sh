# Recordings -> simulation data, automatically (human-hand/auto/driver.py), on c8.
# 1. calibrations in $W/human/calib_sessions (outside the repo; seeded from the repo + hd57)
# 2. every session: per-take camera check -> <s>.takes.json (own calibration or camera dropped for takes where a camera
#    sat elsewhere, e.g. 20261203 CAM_1 7-32 px on 8 takes), redo those takes, shadow/csv/README
# 3. then forever: one driver cycle every 20 min (new uploads: kp on GPUs 3-7, calib, per-take check, convert, report).
# CPU pinned 112-127 (hd slot on C8: 16): take_check 12 procs, batch 14 workers, kp 5 GPUs x 2 threads, one at a time.
while grep -q '^running' $OUT/../hd63_take_check/status 2>/dev/null; do sleep 60; done
PY=$W/env2/bin/python
export PYTHONPATH=$CODE/omnipiano-setup:$CODE/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs:$W/hdextra OMP_NUM_THREADS=1
$PY -c "import pretty_midi, scipy, cv2, mujoco" 2>/dev/null || PY=$W/envhd/bin/python
$PY -c "import pretty_midi, scipy, cv2, mujoco" || exit 3; echo "using $PY"
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; K=$W/human/kp; S=$W/human/sim; SH=$W/human/shadow
CD=$W/human/calib_sessions; R=$W/human/auto_report; T=$W/human/take_check; mkdir -p $CD $R $T
cp -n $CODE/human-hand/calib/sessions/*.json $CD/
for s in 20261112 20261119 20261123 20261125 20261126 20261203; do cp -n $W/runner/results/hd57_rest6/calib/$s.json $CD/; done
cat > $W/hd_kp_py.sh <<EOT
#!/bin/bash
. $W/hdgpu_env.sh
exec \$PY "\$@"
EOT
chmod +x $W/hd_kp_py.sh
H=$CODE/human-hand
for s in $(ls $CD | grep -E '^20[0-9]{6}\.json$' | sed 's/.json//'); do
  if [ ! -f $CD/$s.takes.json ]; then
    (cd $H/calib && taskset -c 112-123 $PY -W ignore take_check.py $D $s $CD/$s.json $T/check_$s.tsv --workers 12 --overrides $CD/$s.takes.json) > $T/check_$s.err 2>&1 || echo "take_check $s failed"
  fi
  n=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['takes']))" $CD/$s.takes.json 2>/dev/null)
  echo "$s takes with overrides: $n"
  [ -d $S/$s ] && [ "${n:-0}" = 0 ] && continue
  (cd $H/recon && taskset -c 112-127 $PY -W ignore batch.py --data $D --kp $K --out $S --session $s --workers 14 --timeout 5400 --only-missing --redo_overrides --calib_dir $CD) > $T/batch_$s.log 2>&1
  tail -1 $T/batch_$s.log
  (cd $H/auto && $PY -c "import sys, driver as d; d._mirror('$S', '$SH', '$s'); d.rebuild_csv('$S', '$s')")
  (cd $H/recon && $PY session_readme.py $S $s --shadow_root $SH --data $D) > /dev/null && head -6 $S/$s/README.md | tail -4
done > $R/redo.txt 2>&1
cp $R/redo.txt $CD/*.takes.json $OUT/ 2>/dev/null
while true; do
  (cd $H/auto && taskset -c 112-127 $PY -W ignore driver.py --data $D --kp $K --sim $S --shadow $SH --calib_dir $CD --python $PY \
      --kp_python $W/hd_kp_py.sh --workers 14 --gpus 3,4,5,6,7 --report $R) > $R/last_cycle.log 2>&1
  (cd $H/auto && $PY scan.py --data $D --kp $K --sim $S --calib_dir $CD) > $R/scan.txt 2>&1
  cp $R/status.json $R/scan.txt $R/last_cycle.log $OUT/ 2>/dev/null; cp $R/alerts.txt $OUT/ 2>/dev/null
  date -u > $OUT/last_cycle_time.txt
  sleep 1200
done
