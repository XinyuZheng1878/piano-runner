#!/bin/bash
# one clip: plan3 search, then the diagnosis replay of its targets
cd "$(dirname "$0")/.."; source diag/env.sh
c=$1
"$PY" piano-runner/code/rm75-plan3/plan3.py --clip $c --K 32 --H 8 --out diag/out_p3/t$c.npz 2>/dev/null | tail -1 > diag/out_p3/p3_$c.json
"$PY" diag/diagnose.py --clip $c --planner plan3 --targets diag/out_p3/t$c.npz --modes real --out diag/out_p3 2>/dev/null | tail -1 > diag/logs/p3_$c.log
