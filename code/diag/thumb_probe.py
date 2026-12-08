"""Where can the L20 thumb tip go with the hand at its home (playing) pose? Sweep the thumb joints directly:
(a) the range the sim's current channel mapping allows, (b) the full MJCF joint ranges (= channels 5/10 swapped)."""
import json, itertools
import numpy as np
from pathlib import Path
import rm75_env as E, plan2 as Q
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][470]
g = E.make_seg_env([c], seed=0); pl = Q.Planner2(g)
side = "right"; hand = pl.hands[side]; ph = pl.ph
a = pl.vec(side, pl.home); q = hand.targets(a)
J = ph.bind(hand.joints)
def tips(qq):
    J.qpos = qq; ph.forward()
    return np.array([ph.named.data.site_xpos[f"{side}_rm75_l20/{side}_{f}_tip"] for f in Q.FINGERS])
t = tips(q); ref = t[1]
print("home tips rel index tip (x fwd along key, y lateral, z up) mm:")
for i in range(5): print(f"  {Q.FINGERS[i]:7s}", np.round((t[i]-ref)*1000, 1))
th = slice(7, 12)  # thumb joints 0..4 in the 28-joint vector
print("home thumb joints", np.round(q[th], 3))
def sweep(r0, r1, r2, r3):
    out = []
    for v in itertools.product(np.linspace(*r0, 7), np.linspace(*r1, 9), np.linspace(*r2, 7), np.linspace(*r3, 7)):
        qq = q.copy(); qq[7], qq[8], qq[9] = v[0], v[1], v[2]; qq[10] = qq[11] = v[3]
        out.append((*v, *((tips(qq)[0] - ref) * 1000)))
    return np.array(out)
for name, rr in [("current mapping (j0 0..0.683, j1 0..0.683)", [(0, .683), (0, .683), (0, .87), (0, 1.29)]),
                 ("full MJCF (j0 -0.297..0.683, j1 0..1.78)", [(-.297, .683), (0, 1.78), (0, .87), (0, 1.29)])]:
    B = sweep(*rr)
    print(name, ": tip z min", B[:, 6].min().round(1), "mm rel index tip;  x", B[:, 4].min().round(0), B[:, 4].max().round(0), " y", B[:, 5].min().round(0), B[:, 5].max().round(0))
    for zc in (0, -10):
        L = B[B[:, 6] <= zc]
        if len(L): print(f"   tip at/below index-tip height {zc} mm: {len(L)} poses, x {L[:,4].min():.0f}..{L[:,4].max():.0f}, y {L[:,5].min():.0f}..{L[:,5].max():.0f}")
        else: print(f"   tip at/below {zc} mm: none")
