# A's clone diverged (machine D's runner started from a copy of it and pushed A's old result files).
# Results in the repo are rewritten by A's runner and job copiers every minute, so align A's clone with origin.
cd $W/runner && git rebase --abort 2>/dev/null; git fetch -q origin && git reset -q --hard origin/main && git status | head -2; git log -1 --format='%cd %s'
