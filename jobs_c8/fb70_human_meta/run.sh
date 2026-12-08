# read-only probe (1 core, ~minutes): human data layout, performer labels, segment stats for the tracker gate
cd $W/human; ls > $OUT/human_ls.txt; ls shadow > $OUT/shadow_ls.txt
for d in shadow/*/; do echo "== $d $(ls $d | wc -l)"; head -3 $d/posture.tsv; done > $OUT/posture_heads.txt 2>&1
find $W/human -maxdepth 5 -name meta.json 2>/dev/null | head -400 > $OUT/meta_paths.txt
PY=$W/env2/bin/python; [ -x $PY ] || PY=python3
OMP_NUM_THREADS=1 $PY - <<'PYEOF' > $OUT/meta_keys.txt 2>&1
import json, collections
paths = [l.strip() for l in open("/dev/stdin")] if False else [l.strip() for l in open(__import__("os").environ["OUT"] + "/meta_paths.txt")]
keys = collections.Counter(); ex = {}
for p in paths:
    try: m = json.load(open(p, encoding="utf-8"))
    except Exception as e: continue
    for k, v in m.items():
        keys[k] += 1
        if k not in ex: ex[k] = (p, str(v)[:200])
print(len(paths), "meta.json")
for k, c in keys.most_common(): print(c, k, ex[k])
PYEOF
OMP_NUM_THREADS=1 $PY - <<'PYEOF' > $OUT/segments.tsv 2>$OUT/segments.err
import numpy as np, glob, os, csv
blk = np.array([0,1,0,0,1,0,1,0,0,1,0,1])[np.arange(88) % 12] == 1
print("file\tep\tframes\tnotes\tblack_frac\tmed_note_frames\tlh_keys\trh_keys\tspan_keys\tposture_kind")
W = os.environ["W"]
for d in sorted(glob.glob(W + "/human/shadow/*/")):
    kind = {}
    if os.path.exists(d + "posture.tsv"):
        for r in csv.DictReader(open(d + "posture.tsv", encoding="utf-8"), delimiter="\t"):
            kind[os.path.splitext(os.path.basename(r["file"]))[0]] = r["posture_kind"].strip()
    for f in sorted(glob.glob(d + "*.npz")):
        st = os.path.splitext(os.path.basename(f))[0]
        if kind.get(st) == "错误": continue
        z = np.load(f); a = z["ach"] > 0.5; ep = z["ep"]
        for e in np.unique(ep):
            x = a[ep == e]; on = x & ~np.r_[np.zeros((1, 88), bool), x[:-1]]
            k = np.where(on)[1]
            if len(k) < 8: continue
            lens = []
            for t, kk in zip(*np.where(on)):
                n = 1
                while t + n < len(x) and x[t + n, kk] and not on[t + n, kk]: n += 1
                lens.append(n)
            print(f"{f}\t{int(e)}\t{len(x)}\t{len(k)}\t{blk[k].mean():.3f}\t{np.median(lens):.1f}\t{(k<39).sum()}\t{(k>=39).sum()}\t{k.max()-k.min()}\t{kind.get(st,'')}")
PYEOF
wc -l $OUT/segments.tsv
