#!/bin/bash
# usage (from the workspace root): piano-runner/code/shadow-plan/run42.sh <name> [cfg json] [ctl module:Class] [jobs]
#   -> diag/out_shadow/attr_<name>.log, one JSON line per clip of diag/clips42.txt
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT/piano-runner/code"
export PY="$ROOT/envs/omni/bin/python" PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CFG="$2"; [ -z "$CFG" ] && CFG="{}"; export CFG CTL="${3:-phrase:PhrasePlanner}"
xargs -P "${4:-8}" -n 1 bash -c '"$PY" shadow-plan/attrib.py "$0" --ctl="$CTL" "$CFG" 2>/dev/null | tail -1' < "$ROOT/diag/clips42.txt" > "$ROOT/diag/out_shadow/attr_$1.log"
wc -l < "$ROOT/diag/out_shadow/attr_$1.log"
