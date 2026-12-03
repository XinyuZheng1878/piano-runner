# Faster GPU env: reuse CUDA 12 / cuDNN 9 libraries already on the shared disk (other envs / uv caches) instead of downloading them.
set -x
ls $W/envgpu/OK 2>/dev/null; ls $W/envgpu/lib/python3.10/site-packages/ 2>/dev/null | grep -i nvidia
for c in $W/.uv_cache_c9 $W/.uv_cache_hd $W/.uv_cache; do ls -d $c/archive-v0/*/nvidia/c* 2>/dev/null | head -20; done
find $W -maxdepth 6 -path "*site-packages/nvidia/cudnn/lib/libcudnn.so*" 2>/dev/null | head
find $W -maxdepth 6 -path "*site-packages/nvidia/cublas/lib/libcublas.so*" 2>/dev/null | head
find $W/.uv_cache_hd -maxdepth 3 -name "*onnxruntime_gpu*" 2>/dev/null | head -3
ls $W/.uv_cache_hd/archive-v0/ 2>/dev/null | wc -l
