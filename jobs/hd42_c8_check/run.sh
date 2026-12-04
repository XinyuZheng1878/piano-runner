# Read-only check of the C8 / G / H runners via shared storage (no changes).
date -u
for f in $W/runner_c8.log $W/runner_g.log $W/runner_h.log; do echo "== $f"; ls -l --time-style=+%FT%T $f 2>&1; tail -20 $f 2>&1; done
echo "== relay heartbeats"; for n in g h; do ls -l --time-style=+%FT%T $W/relay_$n/results/_host_$n.txt 2>&1; head -1 $W/relay_$n/results/_host_$n.txt 2>&1; done
echo "== c8 clone"; cd $W/runner_c8 && git status --short | head; git log --oneline -3; git stash list | head -3
