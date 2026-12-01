ps -eo pid,etime,pcpu,stat,args | grep -E "uv pip|python" | grep -v grep | cut -c1-160
du -sh $W/.uv_cache_c9 2>/dev/null; sleep 20; du -sh $W/.uv_cache_c9 2>/dev/null
find $W/.uv_cache_c9 -newermt "-2 minutes" -type f 2>/dev/null | head -5
ls $W/env2/lib/python3.10/site-packages | grep -E "^torch|^nvidia" | head -30
