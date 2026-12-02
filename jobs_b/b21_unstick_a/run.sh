# Machine A's runner clone is stuck in an interrupted rebase since 07:30: abort it so A reports again.
cd $W/runner && git status | head -2
git rebase --abort 2>&1 || git rebase --quit 2>&1
git -c user.name=piano-runner -c user.email=runner@localhost pull -q --rebase 2>&1
git status | head -3; git log -2 --format='%cd %s'
