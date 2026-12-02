# Read-only: is machine A's training still writing (shared storage), and is A's runner clone stuck?
date -u
for r in sp_470 sp2_261 sp2_137 pr_chunk_137 pr_chunk_507; do echo "== $r"; ls -l --time-style=+%FT%T $W/runs/$r/progress.csv; tail -1 $W/runs/$r/progress.csv; done
echo "== A runner clone"; cd $W/runner && git status | head -8; git log -3 --format='%cd %s' ; ls .git | grep -iE "rebase|merge|lock"
ls -l --time-style=+%FT%T $W/.runner_state/ 2>/dev/null | tail -5
echo "== runner_d clone"; cd $W/runner_d && git status | head -3
