# Bring back a few low-accuracy takes (and the per-take precision/recall table) to find why they score low.
S=$W/human/sim/20261202; D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202; K=$W/human/kp/20261202
$W/env2/bin/python - "$S" > $OUT/per_take.tsv <<'PY'
import glob, json, os, sys
for f in sorted(glob.glob(sys.argv[1] + "/**/replay.json", recursive=True)):
    r = json.load(open(f)); k = r["per_note_f1"]["kinematic"]; p = r["per_note_f1"]["physical"]
    print(os.path.basename(os.path.dirname(f)), r["frames"], k["notes"], *(round(x, 3) for x in (k["precision"], k["recall"], p["precision"], p["recall"], p["f1"], r["best_offset_s"])), sep="\t")
PY
for t in 车尔尼599_TIME_33S_TAKE_15 巴赫BWV847赋格_TIME_26S_TAKE_03 车尔尼599_TIME_58S_TAKE_02 莫扎特K330_TIME_1M1S_TAKE_03; do
  mkdir -p $OUT/$t; cp $S/$t/{tri.npz,fit.npz,replay.json,midi_guide.json,summary.json} $OUT/$t/; cp $D/$t/*.mid $D/$t/meta.json $OUT/$t/; cp $K/$t/CAM_*.npz $OUT/$t/ 2>/dev/null
done
ls $S | head -3; ls $S | wc -l; du -sh $OUT
