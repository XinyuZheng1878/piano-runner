# H: GPU python marker for FB jobs (H's FB runs used env2 on cuda, e.g. fbh1_pure_utd1); check cuda first
OMP_NUM_THREADS=1 $W/env2/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.device_count())" && echo $W/env2/bin/python > $W/.gpu_py_h; cat $W/.gpu_py_h
