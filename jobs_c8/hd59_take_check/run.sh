# Did a camera move within a session?  Per take x camera keyboard-corner shift vs the session calibration (20261203:
# CAM_1 is 32 px off at the session's last take).  All sessions, 1203 first.  12 single-thread procs pinned 112-123 (hd slot 16).
# Then refresh posture labels with meta.json intended_posture (20261202 on).
PY=$W/env2/bin/python; export OMP_NUM_THREADS=1
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; H=$W/runner/results/hd57_rest6/calib; S=$W/human/sim
cd $CODE/human-hand/calib
for SES in 20261203 20261024 20261105 20261109 20261111 20261112 20261119 20261123 20261125 20261126 20261202; do
  C=sessions/$SES.json; [ -f $C ] || C=$H/$SES.json
  [ -f $C ] || { echo "no calib $SES"; continue; }
  taskset -c 112-123 $PY -W ignore take_check.py $D $SES $C $OUT/check_$SES.tsv --workers 12 2> $OUT/check_$SES.err
  $PY - $OUT/check_$SES.tsv <<'PY'
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1]), delimiter="\t") if x["shift_px"]]
bad = [x for x in r if float(x["shift_px"]) > 5]
print(sys.argv[1].split("_")[-1], "rows", len(r), "shift>5px", len(bad), sorted({x["cam"] for x in bad}),
      "first", bad[0]["take"] if bad else "")
PY
done | tee $OUT/check_summary.txt
cd $CODE/human-hand/recon
for SES in 20261024 20261105 20261109 20261111 20261202; do
  $PY session_readme.py $S $SES --shadow_root $W/human/shadow --data $D && cp $S/$SES/README.md $OUT/README_$SES.md
  awk -F, 'NR>1{print $NF}' $S/${SES}_summary.csv | sort | uniq -c | sed "s/^/$SES /"
done | tee $OUT/posture_counts.txt
