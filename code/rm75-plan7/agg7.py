"""Aggregate diag/out_p7/*.json: per variant mean F1 (x1, x30, ideal) and totals. usage: python agg7.py diag/out_p7"""
import glob, json, sys
from collections import defaultdict
R = defaultdict(dict)
for p in glob.glob(sys.argv[1] + "/p7_*.json"):
    d = json.load(open(p))
    for v, r in d.items():
        if isinstance(r, dict):
            R[v][d["clip"]] = r
clips = set.intersection(*[set(x) for x in R.values()]) if R else set()
print(f"{len(clips)} clips in common")
print("| variant | F1 x1 | F1 x30 | F1 perfect arm | notes | no finger | thumb notes | shifts | late moves | late steps | wrong-key frames x30 | of them while moving |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for v, rs in R.items():
    rs = [rs[c] for c in sorted(clips)]
    m = lambda k: sum(r[k]["f1"] for r in rs) / len(rs) if k in rs[0] else float("nan")
    s = lambda k: sum(r[k] for r in rs)
    print(f"| {v} | {m('x1'):.3f} | {m('x30'):.3f} | {m('ideal'):.3f} | {s('notes')} | {s('dropped')} | {s('thumb_notes')} | {s('shifts')} | "
          f"{s('late_moves')} | {s('late_steps')} | {sum(r['x30']['fp'] for r in rs)} | {sum(r['x30']['fp_moving'] for r in rs)} |")
