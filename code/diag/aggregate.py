import json, glob, sys, numpy as np, collections as C
files = sorted(glob.glob(sys.argv[1] + "/*.json")); mode = sys.argv[2] if len(sys.argv) > 2 else "real"
fp, fn, nc = C.Counter(), C.Counter(), C.Counter(); T = C.Counter(); rows = []; notes = []
for f in files:
    d = json.load(open(f))
    for s in d["summary"]:
        if s["mode"] != mode: continue
        fp.update(s["fp_causes"]); fn.update(s["fn_causes"]); nc.update(s["note_causes"])
        T.update(tp=s["tp"], fp=s["fp"], fn=s["fn"])
        rows.append((d["meta"]["name"], d["meta"]["notes_per_s"], s["f1"]))
    notes += [n for n in d["notes"] if n["mode"] == mode]
print(mode, len(rows), "clips; frames", dict(T))
print("F1 mean %.3f median %.3f" % (np.mean([r[2] for r in rows]), np.median([r[2] for r in rows])))
nps = np.array([r[1] for r in rows]); f1 = np.array([r[2] for r in rows])
for lo, hi in [(0, 5), (5, 8), (8, 11), (11, 30)]:
    m = (nps >= lo) & (nps < hi); print(f"  notes/s {lo}-{hi}: {m.sum()} clips, F1 {f1[m].mean():.3f}")
tot_fn = sum(fn.values()); tot_fp = sum(fp.values())
print("missed frames", tot_fn, {k: f"{v/tot_fn:.0%}" for k, v in fn.most_common()})
print("extra frames", tot_fp, {k: f"{v/tot_fp:.0%}" for k, v in fp.most_common()})
tn = sum(nc.values()); print("notes", tn, {k: f"{v/tn:.0%}" for k, v in nc.most_common()})
# per feature: share of notes hit on time, and mean slid-off fraction
def rate(sel, name):
    s = [n for n in notes if sel(n)]
    if s: print(f"  {name:28s} n={len(s):4d}  on-time {np.mean([n['cause']=='hit' for n in s]):.0%}  never {np.mean([not n['hit'] for n in s]):.0%}  slid-front {np.mean([n['slid_front_frac'] for n in s]):.0%}  plan-geom-bad {np.mean([n['geom_bad'] for n in s]):.0%}")
print("by context:")
rate(lambda n: True, "all")
rate(lambda n: n["chord"] == 1, "single note")
rate(lambda n: n["chord"] >= 2, "chord")
rate(lambda n: n["ioi"] <= 2, "<=0.1 s after previous")
rate(lambda n: 3 <= n["ioi"] <= 5, "0.15-0.25 s after previous")
rate(lambda n: n["ioi"] >= 6, ">=0.3 s after previous")
rate(lambda n: n["jump"] < 0.008, "same hand position")
rate(lambda n: n["jump"] >= 0.008, "hand moves")
rate(lambda n: n["jump"] >= 0.05, "hand moves >5 cm")
rate(lambda n: n["rep_finger"], "same finger again <=0.15 s")
rate(lambda n: n.get("black", False), "black key")
for f in (1, 2, 3, 4): rate(lambda n, f=f: n["finger"] == f, f"finger {f}")
rate(lambda n: n["t1"] - n["t0"] >= 6, "held >=0.3 s")
rate(lambda n: n["t1"] - n["t0"] <= 3, "short <=0.15 s")
