#!/usr/bin/env bash
# Job runner for the training server. Runs in tmux, polls this (private) repo, executes new jobs,
# pushes their status and log tails back.
#
#   jobs/<id>/run.sh    a job; started once, in its own process group, cwd = $W, with env
#                       JOB=<id>  W=<work dir>  OUT=<repo>/results/<id>  CODE=<repo>/code
#                       (a job should copy $CODE to its own snapshot before using it)
#   jobs/<id>/kill      present -> the job's whole process group is stopped
#   results/<id>/       status (running / done / failed / killed, exit code), log_tail.txt (last 300 lines),
#                       plus any small files the job writes into $OUT (e.g. progress.csv)
#   results/_host.txt   heartbeat: time, load, memory, disk, running python processes
# Several machines: each runs its own clone with TAG (e.g. _b) and JOBDIR (e.g. jobs_b); jobs placed in
# JOBDIR run on that machine only. The machine started first uses TAG="" and JOBDIR=jobs.
# Only results/ is committed by the runner. The access token is kept outside the repo.
set -u
W=${W:-/inspire/hdd/global_user/xuguangjun-253208580299/piano_rl}
REPO=$(cd "$(dirname "$0")" && pwd)
TAG=${TAG:-}
# a clone named runner_<x> belongs to machine <x>: if TAG was forgotten at start, take it from the folder name
case $(basename "$REPO") in runner_?*) [ -z "$TAG" ] && TAG=_${REPO##*/runner_} ;; esac
JOBDIR=${JOBDIR:-jobs$TAG}
STATE=${STATE:-$W/.runner_state$TAG}; mkdir -p "$STATE" "$REPO/results"
SELF=$(git -C "$REPO" hash-object "$0")
POLL=${POLL:-60}; SYNC_EVERY=${SYNC_EVERY:-3}   # push every SYNC_EVERY polls, and at once on a status change
G() { git -C "$REPO" -c user.name=piano-runner -c user.email=runner@localhost "$@"; }

push_results() {
  G add -A results >/dev/null 2>&1
  G diff --cached --quiet && return
  G commit -qm "results $(date -u +%FT%TZ)"
  for _ in 1 2 3; do G pull -q --rebase --autostash && G push -q && return; sleep 5; done
}

start_job() {  # $1 job dir, $2 out dir, $3 state dir
  local cmd="cd '$W' && JOB='$(basename "$1")' W='$W' OUT='$2' CODE='$REPO/code' bash '$1/run.sh' > '$3/log.txt' 2>&1 < /dev/null; echo \$? > '$3/exit'"
  python3 -c 'import os,sys; os.setsid(); os.execvp("bash", ["bash", "-c", sys.argv[1]])' "$cmd" &
  echo $! > "$3/pid"   # session leader: its pid is the process-group id of everything the job starts
}

tick=0
while true; do
  # a pull --rebase interrupted earlier leaves the clone stuck (no more jobs or reports): drop it and retry
  if [ -d "$REPO/.git/rebase-merge" ] || [ -d "$REPO/.git/rebase-apply" ]; then G rebase --abort 2>/dev/null || G rebase --quit; fi
  # a git process killed mid-write leaves index.lock behind: drop it once it is stale
  find "$REPO/.git/index.lock" -mmin +10 -delete 2>/dev/null
  # results/ files left uncommitted (runner killed between writing and pushing) must not block the pull
  G pull -q --rebase --autostash || true
  # an autostash that failed to re-apply leaves conflicted files: results/ is rewritten every poll, so drop them
  if [ -n "$(git -C "$REPO" ls-files -u)" ]; then G reset -q; G checkout -q -- results; G stash drop -q 2>/dev/null; G pull -q --rebase --autostash || true; fi
  changed=0
  if [ "$(git -C "$REPO" hash-object "$0")" != "$SELF" ]; then exec bash "$0"; fi   # runner updated: restart
  for jd in "$REPO"/$JOBDIR/*/; do
    [ -f "$jd/run.sh" ] || continue
    id=$(basename "$jd"); out=$REPO/results/$id; st=$STATE/$id; mkdir -p "$out" "$st"
    if [ ! -f "$st/pid" ]; then
      start_job "${jd%/}" "$out" "$st"; echo "running since $(date -u +%FT%TZ)" > "$out/status"; changed=1
    fi
    if [ -f "$jd/kill" ] && [ ! -f "$st/killed" ] && [ ! -f "$st/exit" ]; then
      pg=$(cat "$st/pid"); kill -TERM -- -"$pg" 2>/dev/null; sleep 5; kill -KILL -- -"$pg" 2>/dev/null
      touch "$st/killed"; changed=1
    fi
    if [ -f "$st/exit" ] && [ ! -f "$st/reported" ]; then
      e=$(cat "$st/exit"); if [ -f "$st/killed" ]; then s=killed; elif [ "$e" = 0 ]; then s=done; else s=failed; fi
      echo "$s exit=$e $(date -u +%FT%TZ)" > "$out/status"; touch "$st/reported"; changed=1
    elif [ -f "$st/killed" ] && [ ! -f "$st/reported" ]; then
      echo "killed $(date -u +%FT%TZ)" > "$out/status"; touch "$st/reported"; changed=1
    fi
    tail -n 300 "$st/log.txt" 2>/dev/null | cut -c1-400 > "$out/log_tail.txt"
  done
  { date -u +%FT%TZ; uptime; free -g 2>/dev/null | head -2; df -h "$W" | tail -1
    nproc; ps -eo pid,etime,args | grep -E "python" | grep -v -E "grep|multiprocessing|runner" | cut -c1-200; } > "$REPO/results/_host$TAG.txt" 2>&1
  tick=$((tick + 1))
  if [ $changed = 1 ] || [ $((tick % SYNC_EVERY)) = 0 ]; then push_results; fi
  sleep "$POLL"
done
