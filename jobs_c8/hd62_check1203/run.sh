# hd60 stopped 20261203 after 18 takes with no traceback; rerun it after hd60, record exit code + dmesg-free memory info.
while grep -q '^running' $OUT/../hd60_take_check/status 2>/dev/null; do sleep 60; done
PY=$W/envhd/bin/python; export OMP_NUM_THREADS=1; D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
cd $CODE/human-hand/calib
taskset -c 112-123 $PY -X faulthandler -W ignore take_check.py $D 20261203 $W/runner/results/hd57_rest6/calib/20261203.json $OUT/check_20261203.tsv --workers 12 > $OUT/out.txt 2>&1; echo "exit=$?" >> $OUT/out.txt
wc -l $OUT/check_20261203.tsv; tail -5 $OUT/out.txt
awk -F'\t' 'NR>1 && $3>5' $OUT/check_20261203.tsv | head -40
