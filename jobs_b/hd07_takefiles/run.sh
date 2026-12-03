# Copy the small per-take files (meta.json, MIDI, key-marker CSV) of the pilot take into results (no video).
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin/20261202
T=$(ls -d $D/*/ | grep 哈农_No.1_TIME_36S_BPM_100_TAKE_01)
ls -la "$T"
mkdir -p $OUT/files; cd "$T"; for f in *; do case "$f" in *.mp4|*.avi|*.wav|*.cal|*.cap) ;; *) cp "$f" $OUT/files/ ;; esac; done
cat $OUT/files/*.json | head -80; ls -la $OUT/files
