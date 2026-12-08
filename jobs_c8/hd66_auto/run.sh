# Relaunch of hd64_auto's loop after the C8 restart (calibrations, per-take overrides and the redo are already done).
# One driver cycle every 20 min: new uploads -> kp on GPUs 3-7, calib, per-take check, convert, report. CPU 112-127.
PY=$W/env2/bin/python
export PYTHONPATH=$CODE/omnipiano-setup:$CODE/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs:$W/hdextra OMP_NUM_THREADS=1
$PY -c "import pretty_midi, scipy, cv2, mujoco" 2>/dev/null || PY=$W/envhd/bin/python
$PY -c "import pretty_midi, scipy, cv2, mujoco" || exit 3; echo "using $PY"
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; K=$W/human/kp; S=$W/human/sim; SH=$W/human/shadow
CD=$W/human/calib_sessions; R=$W/human/auto_report; H=$CODE/human-hand
while true; do
  (cd $H/auto && taskset -c 112-127 $PY -W ignore driver.py --data $D --kp $K --sim $S --shadow $SH --calib_dir $CD --python $PY \
      --kp_python $W/hd_kp_py.sh --workers 14 --gpus 3,4,5,6,7 --report $R) > $R/last_cycle.log 2>&1
  (cd $H/auto && $PY scan.py --data $D --kp $K --sim $S --calib_dir $CD) > $R/scan.txt 2>&1
  cp $R/status.json $R/scan.txt $R/last_cycle.log $OUT/ 2>/dev/null; cp $R/alerts.txt $OUT/ 2>/dev/null
  date -u > $OUT/last_cycle_time.txt
  sleep 1200
done
