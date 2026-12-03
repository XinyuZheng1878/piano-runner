#!/usr/bin/env bash
# Runner for a machine WITHOUT GitHub access that shares the /inspire storage.
#   bash runner_local.sh <name>      e.g. g
# Jobs:    $W/relay_<name>/jobs/<id>/run.sh   (copied there from jobs_<name>/ by a relay job on a connected machine)
# Kill:    $W/relay_<name>/jobs/<id>/kill
# Results: $W/relay_<name>/results/<id>/{status,log_tail.txt,...} and results/_host_<name>.txt (the relay pushes them)
# Code for jobs: CODE=$W/runner/code (machine A's clone, pulled every minute).
set -u
N=$1; W=${W:-/inspire/hdd/global_user/xuguangjun-253208580299/piano_rl}
R=$W/relay_$N; STATE=$W/.runner_state_local_$N; mkdir -p "$R/jobs" "$R/results" "$STATE"
CODE=${CODE:-$W/runner/code}
start_job() {
  local cmd="cd '$W' && JOB='$(basename "$1")' W='$W' OUT='$2' CODE='$CODE' bash '$1/run.sh' > '$3/log.txt' 2>&1 < /dev/null; echo \$? > '$3/exit'"
  python3 -c 'import os,sys; os.setsid(); os.execvp("bash", ["bash", "-c", sys.argv[1]])' "$cmd" &
  echo $! > "$3/pid"
}
while true; do
  for jd in "$R"/jobs/*/; do
    [ -f "$jd/run.sh" ] || continue
    id=$(basename "$jd"); out=$R/results/$id; st=$STATE/$id; mkdir -p "$out" "$st"
    if [ ! -f "$st/pid" ]; then start_job "${jd%/}" "$out" "$st"; echo "running since $(date -u +%FT%TZ)" > "$out/status"; fi
    if [ -f "$jd/kill" ] && [ ! -f "$st/killed" ] && [ ! -f "$st/exit" ]; then
      pg=$(cat "$st/pid"); kill -TERM -- -"$pg" 2>/dev/null; sleep 5; kill -KILL -- -"$pg" 2>/dev/null; touch "$st/killed"
    fi
    if [ -f "$st/exit" ] && [ ! -f "$st/reported" ]; then
      e=$(cat "$st/exit"); if [ -f "$st/killed" ]; then s=killed; elif [ "$e" = 0 ]; then s=done; else s=failed; fi
      echo "$s exit=$e $(date -u +%FT%TZ)" > "$out/status"; touch "$st/reported"
    elif [ -f "$st/killed" ] && [ ! -f "$st/reported" ]; then
      echo "killed $(date -u +%FT%TZ)" > "$out/status"; touch "$st/reported"
    fi
    tail -n 300 "$st/log.txt" 2>/dev/null | cut -c1-400 > "$out/log_tail.txt"
  done
  { date -u +%FT%TZ; uptime; free -g 2>/dev/null | head -2; nproc; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
    ps -eo pid,etime,args | grep -E "python" | grep -v -E "grep|multiprocessing|runner" | cut -c1-200; } > "$R/results/_host_$N.txt" 2>&1
  sleep 60
done
