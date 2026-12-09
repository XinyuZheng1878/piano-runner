# Stop the labmate's GPU placeholder jobs on C8 (lwm-supervised-coi / pianocoi-swift). The user confirmed with the labmate (2026-12-09) that they only hold the GPUs and may be killed.
# Touches only processes whose command line matches those two patterns; logs before/after.
PAT='lwm-supervised-coi|pianocoi-swift'
echo "== before $(date -u +%FT%TZ)"; ps -eo pid,etime,args | grep -E "$PAT" | grep -v grep | cut -c1-200 | tee $OUT/before.txt | wc -l
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee $OUT/gpu_before.txt
pkill -TERM -f "$PAT"; sleep 20
left=$(ps -eo pid,args | grep -E "$PAT" | grep -v grep | wc -l); echo "left after TERM: $left"
[ "$left" -gt 0 ] && { pkill -KILL -f "$PAT"; sleep 5; }
echo "== after $(date -u +%FT%TZ)"; ps -eo pid,etime,args | grep -E "$PAT" | grep -v grep | cut -c1-200 | tee $OUT/after.txt | wc -l
sleep 30; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee $OUT/gpu_after.txt
