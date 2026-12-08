#!/bin/bash
# usage: diag/run_p7.sh <variants> [jobs] [extra env assignments...] -> diag/out_p7/p7_<clip>_<variants>.json, 42 clips
cd "$(dirname "$0")/.."; source diag/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PY V="$1" OUT="${OUT:-diag/out_p7}"
mkdir -p "$OUT"
xargs -P "${2:-6}" -n 1 bash -c '"$PY" piano-runner/code/rm75-plan7/eval7.py --clip "$0" --variants "$V" --out "$OUT" 2>/dev/null | tail -1' < diag/clips42.txt > "$OUT/log_$1.txt"
