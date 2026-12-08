"""PLAN.md read: paired per-segment F1 difference R-rel - R-sac on the fixed unseen eval set, per seed pair.

usage: python fb/pair_read.py --pair s0=<rrel eval_f1.csv>,<rsac eval_f1.csv> --pair s1=... [--step 15000000] [--out x.json]
Stop rule (PLAN.md): stop an R-rel seed only if the upper end of the 95% bootstrap CI of its paired difference < -0.02.
Without --step, uses the latest step both runs have.
"""
import argparse, csv, json
from collections import defaultdict
import numpy as np


def load(path):
    out = defaultdict(dict)                     # step -> file -> f1 (unseen only)
    for r in csv.DictReader(open(path)):
        if r["group"] == "unseen":
            out[int(r["steps"])][r["file"]] = float(r["f1"])
    return out


def boot(d, n=10000, seed=0):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def read(a_csv, b_csv, step=None, margin=-0.02):
    A, B = load(a_csv), load(b_csv)
    steps = sorted(set(A) & set(B))
    if not steps:
        return None
    s = step if step is not None else steps[-1]
    if s not in A or s not in B:
        return dict(step=s, missing=True, common_steps=steps[-3:])
    files = sorted(set(A[s]) & set(B[s])); d = [A[s][f] - B[s][f] for f in files]
    lo, hi = boot(d)
    return dict(step=s, n=len(files), rrel=float(np.mean([A[s][f] for f in files])), rsac=float(np.mean([B[s][f] for f in files])),
                diff=float(np.mean(d)), ci95=[lo, hi], stop_rrel=bool(hi < margin),
                curve=[(t, float(np.mean([A[t][f] for f in files if f in A[t]])), float(np.mean([B[t][f] for f in files if f in B[t]])))
                       for t in steps])


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--step", type=int); ap.add_argument("--out")
    a = ap.parse_args(argv); res = {}
    for p in a.pair:
        name, files = p.split("=", 1); x, y = files.split(",")
        res[name] = read(x, y, a.step)
    ok = [r for r in res.values() if r and "diff" in r]
    if len(ok) == len(res) and ok:
        d = np.concatenate([[r["diff"]] for r in ok])
        res["mean_over_seeds"] = float(d.mean())
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "curve"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
