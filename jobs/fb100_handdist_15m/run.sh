# handdist v2 + wrong / adj-wrong / jerk on saved eval rollouts, R-rel vs R-sac paired per seed, every saved step so far (15M read; runs resumed on G/H/C8 into the same run dirs).
# Rollouts live on C8's run dirs under the shared $W. 2 cores on A (planner/handdist slot).
SNAP=$W/snap/$JOB; rm -rf $SNAP; mkdir -p $W/snap; cp -r $CODE $SNAP; cd $SNAP/controller-baseline
export PYTHONPATH=$SNAP/omnipiano-setup:$SNAP/controller-baseline:$W/omnipiano:$W/omnipiano/omnipiano/envs OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$W/env2/bin/python; ls $W/runs/fb8[2-5]_*/rollouts/ | tail -40
r(){ ls $W/runs/$1/rollouts/eval_*.npz | paste -sd, -; }
for p in "s0 fb82_rrel_s0 fb84_rsac_s0" "s1 fb83_rrel_s1 fb85_rsac_s1"; do set -- $p
  $PY -W ignore -c "import torch; torch.set_num_threads(2); import sys, runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" fb/handdist.py score --ref $W/handlike/handdist_ref_v2.npz --out $OUT/handdist_$1.json --run rrel=$(r $2) --run rsac=$(r $3) 2>&1 | grep -v "fingering reward" | tail -5
done
$PY - $OUT <<'PYEOF'
import json, sys
for s in ("s0", "s1"):
    d = json.load(open(f"{sys.argv[1]}/handdist_{s}.json"))
    for st, v in d.get("paired", {}).items():
        print(s, st, "rrel", {k: round(d["rrel"][st][k], 3) for k in ("human_dist", "human_dist_posture", "human_dist_motion", "wrong_rate", "adj_wrong_rate", "jerk")})
        print(s, st, "rsac", {k: round(d["rsac"][st][k], 3) for k in ("human_dist", "human_dist_posture", "human_dist_motion", "wrong_rate", "adj_wrong_rate", "jerk")})
        print(s, st, "diff", {k: (round(x["diff"], 3), [round(c, 3) for c in x["ci95"]]) for k, x in v.items()})
PYEOF
