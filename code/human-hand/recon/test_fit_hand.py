"""Synthetic check of the hand IK: random poses of the model's own hands -> keypoints -> IK from rest recovers them."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fit_hand as F, scene, mujoco

phys, _, _ = scene.physics()
iks = {0: F.HandIK(phys, "lh"), 1: F.HandIK(phys, "rh")}
rng = np.random.default_rng(0); q0 = phys.data.qpos.copy(); errs = []
for trial in range(5):
    phys.data.qpos[:] = q0
    for ik in iks.values():
        lo, hi = np.where(ik.limited, ik.lo, -0.3), np.where(ik.limited, ik.hi, 0.3)
        q = rng.uniform(lo, hi) * 0.5
        q[:3] = rng.uniform(-0.05, 0.05, 3)            # wrist slides
        q[3:6] = rng.uniform(-0.4, 0.4, 3)             # wrist rotations
        phys.data.qpos[ik.qadr] = q
    mujoco.mj_kinematics(phys.model.ptr, phys.data.ptr)
    Y = {h: ik.points().copy() for h, ik in iks.items()}
    phys.data.qpos[:] = q0
    for h, ik in iks.items():
        errs.append(ik.solve(Y[h], iters=100).max())
print("max keypoint error per trial (mm):", np.round(np.array(errs) * 1000, 3))
assert np.median(errs) < 0.002, errs
