# Check planner_f06 files load and are non-empty (du printed 512 for the dir). 1 core, seconds.
ls -la $W/experts/planner_f06 | head -5; ls -la $W/experts/planner_f06 | awk '{s+=$5} END{print "bytes", s}'
$W/env2/bin/python -c "
import numpy as np, glob
fs = sorted(glob.glob('$W/experts/planner_f06/*.npz')); n = 0
for f in fs:
    z = np.load(f); assert len(z['obs']) == len(z['act']) == len(z['ep']) and len(z['obs']) > 0 and (z['f1'] >= .6).all(); n += len(z['obs'])
print('files', len(fs), 'frames', n)"
