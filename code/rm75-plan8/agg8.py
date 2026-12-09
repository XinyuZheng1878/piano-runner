"""Aggregate diag/out_p8/*.json: per variant mean F1 (x1, x30, ideal) and totals. usage: python agg8.py diag/out_p8"""
import glob, json, sys
from collections import defaultdict
R = defaultdict(dict)
for p in glob.glob(sys.argv[1] + "/p8_*.json"):
    d = json.load(open(p))
    for v, r in d.items():
        if isinstance(r, dict):
            R[v][d["clip"]] = r
clips = set.intersection(*[set(x) for x in R.values()]) if R else set()
print(f"{len(clips)} clips in common")
print("| variant | F1 x1 | F1 x30 | F1 perfect arm | tp x30 | fp x30 | fn x30 | late moves | late steps | cut notes |")
print("|---|---|---|---|---|---|---|---|---|---|")
for v, rs in R.items():
    rs = [rs[c] for c in sorted(clips)]
    m = lambda k: sum(r[k]["f1"] for r in rs) / len(rs) if k in rs[0] else float("nan")
    s = lambda k: sum(r.get(k, 0) for r in rs)
    x = lambda k: sum(r["x30"][k] for r in rs) if "x30" in rs[0] else 0
    print(f"| {v} | {m('x1'):.3f} | {m('x30'):.3f} | {m('ideal'):.3f} | {x('tp')} | {x('fp')} | {x('fn')} | {s('late_moves')} | {s('late_steps')} | {s('cut')} |")
