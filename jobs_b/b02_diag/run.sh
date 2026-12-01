for e in env2 env_cpu; do echo "== $e"; ls -la $W/$e/bin/python; PYTHONPATH=$W/piano_upload/omnipiano-setup $W/$e/bin/python -c 'import omnipiano, torch; print("ok", torch.__version__)' 2>&1 | tail -3; done
ps -eo pid,etime,args | grep -E "uv " | grep -v grep | cut -c1-160; du -sh $W/.uv_cache_b; echo "INDEX_URL=$INDEX_URL"
curl -s -o /dev/null -w "mirror: %{speed_download} B/s\n" -m 20 "$INDEX_URL/numpy/"
