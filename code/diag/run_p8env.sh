#!/bin/bash
# usage: diag/run_p8env.sh <name> <clips file> "<ENV=.. ENV=..>"  -> diag/out_p8env/<name>/ (variant all_c01, modes x1,x30)
cd "$(dirname "$0")/.."; source diag/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PY OUT="diag/out_p8env/$1" ENVS="$3"
mkdir -p "$OUT"
xargs -P 8 -n 1 bash -c 'env $ENVS "$PY" piano-runner/code/rm75-plan8/eval8.py --clip "$0" --variants all_c01 --modes x1,x30 --out "$OUT" 2>/dev/null | tail -1' < "$2" > "$OUT/log.txt"
