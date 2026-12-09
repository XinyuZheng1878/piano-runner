"""Summarise attr_<name>.log files: mean F1 per notes/s bucket, frame causes (share of all wanted frames for fn,
of all frames for fp). usage: python agg_attr.py diag/out_shadow/attr_a.log [more logs]"""
import json, sys, collections as C
B = [(0, 6), (6, 9), (9, 12), (12, 99)]
for p in sys.argv[1:]:
    R = [json.loads(l) for l in open(p) if l.strip()]
    print(f"\n## {p.split('/')[-1]}  ({len(R)} clips)  mean F1 {sum(r['f1'] for r in R) / len(R):.3f}")
    print("| notes/s | clips | F1 | tp | fn | fp | " + " | ".join(["fn:" + c for c in ("plan_off", "track_off", "not_down", "down_silent", "onset_delay", "release_early")]) + " | fp: moving | fp: still | fp: early/late |")
    print("|" + "---|" * 15)
    for lo, hi in B + [(0, 99)]:
        rs = [r for r in R if lo <= r["nps"] < hi]
        if not rs:
            continue
        fn = C.Counter(); fp = C.Counter()
        for r in rs:
            fn.update(r["fn_causes"]); fp.update(r["fp_causes"])
        tp = sum(r["tp"] for r in rs); fnn = sum(r["fn"] for r in rs); fpn = sum(r["fp"] for r in rs)
        mv = sum(v for k, v in fp.items() if k.startswith("moving")); st = sum(v for k, v in fp.items() if k.startswith("still"))
        el = fp["early_press"] + fp["late_release"]
        name = "all" if (lo, hi) == (0, 99) else f"{lo}-{hi if hi < 99 else ''}"
        print(f"| {name} | {len(rs)} | {sum(r['f1'] for r in rs) / len(rs):.3f} | {tp} | {fnn} | {fpn} | " + " | ".join(str(fn[c]) for c in ("plan_off", "track_off", "not_down", "down_silent", "onset_delay", "release_early")) + f" | {mv} | {st} | {el} |")
    fp = C.Counter(); [fp.update(r["fp_causes"]) for r in R]; fn = C.Counter(); [fn.update(r["fn_causes"]) for r in R]
    print("fn detail:", dict(fn.most_common())); print("fp detail:", dict(fp.most_common()))
