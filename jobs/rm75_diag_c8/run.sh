# Check whether the C8 Bach/Mozart runs still write to the shared run dirs (C8 stopped reporting 12-03 11:56Z).
date -u
for r in rm75t_470_v3 rm75s_261_v3; do echo "== $r"; ls -la --time-style=+%FT%T $W/runs/$r | head -20; tail -3 $W/runs/$r/progress.csv; done
