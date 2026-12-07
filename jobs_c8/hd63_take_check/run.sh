# Per take x camera keyboard-corner shift for every session.  hd59/60/62 wrote straight into $OUT and the runner's git
# sync replaced the files while open (rows lost); write to $W/human/take_check and copy at the end.
# 12 single-thread procs pinned 112-123 (hd slot on C8: 16).
while grep -q '^running' $OUT/../hd60_take_check/status 2>/dev/null; do sleep 60; done
PY=$W/envhd/bin/python; export OMP_NUM_THREADS=1
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; H=$W/runner/results/hd57_rest6/calib; T=$W/human/take_check; mkdir -p $T
cd $CODE/human-hand/calib
for SES in 20261203 20261125 20261024 20261105 20261109 20261111 20261112 20261119 20261123 20261126 20261202; do
  C=sessions/$SES.json; [ -f $C ] || C=$H/$SES.json
  [ -f $C ] || { echo "no calib $SES"; continue; }
  taskset -c 112-123 $PY -W ignore take_check.py $D $SES $C $T/check_$SES.tsv --workers 12 > $T/check_$SES.err 2>&1; echo "exit $?" >> $T/check_$SES.err
  $PY - $T/check_$SES.tsv <<'PY'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1]), delimiter="\t")); ok = [x for x in r if x["shift_px"]]
bad = [x for x in ok if float(x["shift_px"]) > 5]
print(sys.argv[1].split("_")[-1], "rows", len(r), "measured", len(ok), "shift>5px", len(bad), sorted({x["cam"] for x in bad}),
      "first", bad[0]["take"] if bad else "")
PY
  cp $T/check_$SES.tsv $T/check_$SES.err $OUT/
done > $T/summary.txt 2>&1
cp $T/summary.txt $OUT/check_summary.txt; cat $T/summary.txt
