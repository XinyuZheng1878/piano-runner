ps -eo pid,etime,pcpu,args | grep -E "uv |curl" | grep -v grep | cut -c1-200
ls -la /proc/$(pgrep -n -f "uv pip install")/fd 2>/dev/null | grep -c socket
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
curl -s -o /dev/null -w "pytorch.org big file: %{speed_download} B/s\n" -m 25 https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl
curl -s -o /dev/null -w "mirror: %{speed_download} B/s\n" -m 25 "$INDEX_URL/nvidia-nccl-cu12/"
