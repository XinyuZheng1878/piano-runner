# Read-only inventory of all ShangYin sessions (no changes).
D=/inspire/hdd/global_user/xuguangjun-253208580299/data/ShangYin
for s in $(ls $D); do
  echo "=== $s"
  echo "takes(mid): $(find $D/$s -name '*.mid' | wc -l)  meta.json: $(find $D/$s -name meta.json | wc -l)"
  echo "videos by name:"; find $D/$s -iname 'CAM_*' -type f | sed 's#.*/##' | sort | uniq -c
  echo "dirs depth sample:"; find $D/$s -name '*.mid' | head -3 | sed "s#$D/##"
  echo "有误: $(find $D/$s -path '*有误*' -name '*.mid' | wc -l)"
  echo "kp done: $(find $W/human/kp/$s -name 'CAM_*.npz' 2>/dev/null | wc -l)"
  f=$(find $D/$s -name meta.json | head -1); [ -n "$f" ] && head -c 600 "$f" && echo
  t=$(dirname "$(find $D/$s -name '*.mid' | head -1)"); ls -la "$t" | head -20
done
du -sh $D/* 2>/dev/null
