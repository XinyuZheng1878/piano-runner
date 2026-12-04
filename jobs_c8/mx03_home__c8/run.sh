# Read-only probe: is HOME persistent, could a login hook auto-start the runner.
echo "HOME=$HOME user=$(whoami) host=$(hostname)"; df -h "$HOME" | tail -1; ls -la "$HOME"/.bashrc "$HOME"/.profile "$HOME"/.bash_profile 2>&1
echo SHELL=$SHELL; grep -c . "$HOME/.bashrc" 2>/dev/null; tail -5 "$HOME/.bashrc" 2>/dev/null
ls -la /etc/profile.d 2>/dev/null | tail -5; which crontab cron tmux 2>&1; ps -eo pid,ppid,etime,args | grep -E "runner|^ *1 " | grep -v grep | cut -c1-150
env | grep -iE "^(INSPIRE|JOB|TASK|POD|KUBERNETES_SERVICE_HOST)" | cut -c1-80 | head
