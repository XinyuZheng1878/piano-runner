"""Thumb channel settings (0 root1, 5 yaw, 10 roll, 11 tip) placing the thumb tip next to the index tip at the same
height, one or two white keys towards the thumb side; with the sim's current channel limits."""
import json, itertools
import numpy as np
from pathlib import Path
import rm75_env as E, plan2 as Q
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][470]
g = E.make_seg_env([c], seed=0); pl = Q.Planner2(g)
for side in ("right", "left"):
    ao, ho = Q.SIDE[side]; a = pl.vec(side, pl.home); t = pl.tips(side, a); ref = t[1]
    sgn = np.sign(t[4, 1] - t[1, 1])  # +1 if little finger is at +y
    lo = [g.lo[ho + c] for c in (0, 5, 10, 11)]; hi = [g.hi[ho + c] for c in (0, 5, 10, 11)]
    R = []
    for v in itertools.product(*[np.linspace(l, h, 11) for l, h in zip(lo, hi)]):
        b = a.copy(); b[7 + 0], b[7 + 5], b[7 + 10], b[7 + 11] = v
        R.append((*v, *((pl.tips(side, b)[0] - ref) * 1000 * np.array([1, sgn, 1]))))
    R = np.array(R)
    print(side, "little at", "+y" if sgn > 0 else "-y", "; channel lo", np.round(lo), "hi", np.round(hi))
    for ty in (-24, -48):
        d = np.abs(R[:, 4] - 0) / 3 + np.abs(R[:, 5] - ty) + np.abs(R[:, 6] - 0)
        for i in np.argsort(d)[:3]:
            print(f"   want y {ty}: ch0 {R[i,0]:.0f} ch5 {R[i,1]:.0f} ch10 {R[i,2]:.0f} ch11 {R[i,3]:.0f} -> tip x {R[i,4]:.0f} y {R[i,5]:.0f} z {R[i,6]:.0f} mm")
