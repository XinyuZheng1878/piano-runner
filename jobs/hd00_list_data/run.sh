# Inventory of the human performance data (read-only).
for R in /inspire/hdd/project/public/*xuguangjun*/data /inspire/hdd/project/*/xuguangjun*/data /inspire/hdd/global_user/xuguangjun-253208580299/data; do
  for D in $R; do [ -d "$D" ] || continue; echo "=== $D"; ls $D; done
done 2>/dev/null
ls -d /inspire/hdd/project/*/ 2>/dev/null | head -20
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
for P in /inspire/hdd/project/*/*/data/ShangYin /inspire/hdd/project/*/data/ShangYin; do [ -d "$P" ] && D=$P && echo "FOUND $P"; done 2>/dev/null
echo "=== using $D"; du -sh $D 2>/dev/null
find $D -maxdepth 3 -type d | head -60
echo "=== one take"; T=$(find $D -mindepth 3 -maxdepth 3 -type d | head -1); echo $T; ls -la $T; find $T -maxdepth 2 | head -40
for f in $(find $T -name "*.csv" | head -2); do echo "--- $f"; head -c 600 $f; echo; wc -l $f; done
for f in $(find $T -name "*.json" -o -name "*.yaml" -o -name "*.txt" | head -5); do echo "--- $f"; head -c 1500 $f; echo; done
echo "=== counts"; find $D -name "*.mid*" | wc -l; find $D \( -name "*.mp4" -o -name "*.avi" -o -name "*.mov" -o -name "*.mkv" \) | wc -l
find $D \( -iname "*calib*" -o -iname "*intrinsic*" -o -iname "*extrinsic*" \) | head
