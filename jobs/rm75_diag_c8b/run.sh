# Full eval curves of the finished C8 Bach/Mozart runs, and whether anything of theirs still runs.
for r in rm75t_470_v3 rm75s_261_v3; do echo "== $r"; awk -F, 'NR>1{printf "%d:%.3f ", $1/10000, $4} END{print ""}' $W/runs/$r/progress.csv; sort -t, -k4 -n $W/runs/$r/progress.csv | tail -1; done
ls $W/exports | grep -E '470|261'
