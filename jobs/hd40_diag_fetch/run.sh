# Bring back a few low-accuracy takes to find why they score low (no brace expansion: the runner shell is sh).
S=$W/human/sim/20261202; D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202; K=$W/human/kp/20261202
for t in 车尔尼599_TIME_33S_TAKE_15 巴赫BWV847赋格_TIME_26S_TAKE_03 车尔尼599_TIME_58S_TAKE_02 莫扎特K330_TIME_1M1S_TAKE_03 哈农_No.1_TIME_36S_BPM_100_TAKE_02; do
  mkdir -p $OUT/$t
  for f in tri.npz fit.npz replay.json midi_guide.json summary.json; do cp "$S/$t/$f" $OUT/$t/; done
  cp $D/$t/*.mid $D/$t/meta.json $OUT/$t/; cp $K/$t/CAM_*.npz $OUT/$t/
done
du -sh $OUT
