# Why did take_check see only 18 takes of 20261203?  Seconds.
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261203
$W/envhd/bin/python - $D <<'PY'
import glob, os, sys, json
D = sys.argv[1]
m = glob.glob(os.path.join(D, "**", "*.mid"), recursive=True); print("glob mids", len(m))
ts = sorted({os.path.dirname(x) for x in m}); print("take dirs", len(ts))
k = []
for t in ts:
    try: k.append((json.load(open(os.path.join(t, "meta.json")))["timing"]["wall_start_ms"], os.path.basename(t)))
    except Exception as e: k.append((None, os.path.basename(t) + " ERR " + repr(e)[:80]))
for x in k[:3] + k[-3:]: print(x)
print("no meta time", sum(1 for x in k if x[0] is None))
PY
find $D -maxdepth 1 | head -3; find $D -name "*.mid" | wc -l; ls $D | sed 's/_TIME.*//' | sort | uniq -c
