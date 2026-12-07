# Every folder under ShangYin: takes (*.mid), videos, keypoints, converted takes, size, newest file. Single thread.
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin; K=$W/human/kp; S=$W/human/sim
ls -la $D > $OUT/ls.txt
printf "folder\ttakes_mid\tvideos\tkp\tsim\tsize\tnewest\n" > $OUT/inventory.tsv
for d in $D/*/; do s=$(basename $d)
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$s" "$(find $d -name '*.mid' | wc -l)" "$(find $d \( -name 'CAM_*.avi' -o -name 'CAM_*.mp4' \) | wc -l)" \
    "$(find $K/$s -name 'CAM_*.npz' 2>/dev/null | wc -l)" "$(find $S/$s -name sim_data.npz 2>/dev/null | wc -l)" "$(du -sh $d 2>/dev/null | cut -f1)" \
    "$(find $d -type f -printf '%TY-%Tm-%Td_%TH:%TM\n' | sort | tail -1)" >> $OUT/inventory.tsv
done
cat $OUT/inventory.tsv
for d in $D/*/; do echo "== $(basename $d)"; find $d -maxdepth 2 | head -8; done > $OUT/tree.txt
