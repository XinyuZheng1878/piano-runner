# Keyboard calibration of the new sessions (CAM_1/3/5, seeded from 20261202). 4 processes x 1 thread. Writes calib json + overlays into $OUT.
PY=$W/envhd/bin/python; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
cd $CODE/human-hand/calib
for s in 20261105 20261109 20261111 20261112; do
  $PY -W ignore session_calib.py $D $s sessions/20261202.json $OUT/$s.json --vis_dir $OUT/vis --cams CAM_1 CAM_3 CAM_5 > $OUT/$s.log 2>&1 &
done
wait; cat $OUT/*.log
