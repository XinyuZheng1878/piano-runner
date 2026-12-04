# read-only check of the human shadow batch before fb40/fb41
PY=$(cat $W/.gpu_py_c8)
$PY - <<'P'
import numpy as np, glob
fs=sorted(glob.glob('/inspire/hdd/global_user/xuguangjun-253208580299/piano_rl/human/shadow/20261202/*.npz'))
print('files',len(fs)); bad=0; rows=0; eps=0
for f in fs:
    d=np.load(f); o=d['obs']; e=d['ep']; a=d['ach']
    ok = o.ndim==2 and o.shape[1]>=223 and len(e)==len(o)==len(a) and a.shape[1]==88 and np.all(np.diff(e)>=0) and np.isfinite(o).all()
    ok = ok and np.array_equal((o[:,104:192]>0.5), a>0.5)
    rows+=len(o); eps+=len(np.unique(e))
    if not ok: bad+=1; print('BAD',f.split('/')[-1],o.shape,a.shape)
print('bad',bad,'rows',rows,'episodes',eps,'minutes',round(rows/20/60,1))
P
