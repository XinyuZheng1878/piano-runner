# Why is the env build slow? processes, cache size, download speed.
ps -eo pid,etime,pcpu,args | grep -E "uv |pip" | grep -v grep | cut -c1-200
du -sh $W/.uv_cache 2>/dev/null; ls $W/env2/lib/python3.10/site-packages 2>/dev/null | wc -l
curl -s -o /dev/null -w "pypi files: %{speed_download} B/s\n" -m 20 https://files.pythonhosted.org/packages/source/n/numpy/numpy-2.2.6.tar.gz
curl -s -o /dev/null -w "pytorch.org: %{speed_download} B/s\n" -m 20 https://download.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl
