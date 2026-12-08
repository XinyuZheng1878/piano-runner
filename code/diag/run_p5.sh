#!/bin/bash
cd "$(dirname "$0")/.."; source diag/env.sh
"$PY" piano-runner/code/rm75-plan5/ladder.py --clip $1 --out diag/out_p5 2>/dev/null | tail -1
