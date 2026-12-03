"""Fit the simulated human hands to 3D hand keypoints (piano frame), frame by frame (inverse kinematics).

1. Bone lengths of this player: median over the take of every keypoint-to-keypoint segment -> rest keypoints
   (template directions, measured lengths) -> the player's own hand model (human_hand.hand_xml).
2. Per frame, damped least squares on the 27 joints of each hand, warm-started from the previous frame, with joint
   limits; missing keypoints are skipped.

usage: python recon/fit_hand.py <tri.npz> <out.npz>
Output: qpos (n, nq) of the whole scene (piano keys at rest), hand joint names, per-keypoint fit error (n, 2, 21) m,
rest keypoints of both hands.
"""
import argparse, json, os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import human_hand as H
import scene

PARENT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 0, 6: 5, 7: 6, 8: 7, 9: 0, 10: 9, 11: 10, 12: 11, 13: 0, 14: 13, 15: 14, 16: 15,
          17: 0, 18: 17, 19: 18, 20: 19}
# keypoint -> (body suffix or site suffix) in the hand model
KP_TARGET = {0: ("body", "wrist")}
for f, ids in H.FINGERS.items():
    seg = ["cmc", "mcp", "ip"] if f == "th" else ["mcp", "pip", "dip"]
    for i, s in zip(ids[:3], seg):
        KP_TARGET[i] = ("body", f"{f}_{s}")
    KP_TARGET[ids[3]] = ("site", f"{f}_tip")


def bone_lengths(X):
    """X (n, 21, 3) one hand -> median length of each segment (dict child -> metres)."""
    L = {}
    for c, p in PARENT.items():
        d = np.linalg.norm(X[:, c] - X[:, p], axis=-1)
        L[c] = float(np.nanmedian(d)) if np.isfinite(d).any() else None
    return L


def rest_from_lengths(L):
    """Template rest pose (right-hand frame) with this player's segment lengths."""
    k = H.default_rest_keypoints(); out = k.copy()
    for c in sorted(PARENT):          # parents come first in index order
        p = PARENT[c]; v = k[c] - k[p]
        Lc = L.get(c) or np.linalg.norm(v)
        Lc = float(np.clip(Lc, 0.5 * np.linalg.norm(v), 1.6 * np.linalg.norm(v)))   # guard against bad medians
        out[c] = out[p] + v / np.linalg.norm(v) * Lc
    return out


class HandIK:
    def __init__(self, physics, side):
        self.m, self.d = physics.model.ptr, physics.data.ptr
        pre = f"{side}_human_hand/{side}_"
        name = lambda t, s: mujoco.mj_name2id(self.m, t, pre + s)
        self.targets = []
        for j in range(21):
            kind, s = KP_TARGET[j]
            if kind == "body":
                self.targets.append(("body", name(mujoco.mjtObj.mjOBJ_BODY, s)))
            else:
                self.targets.append(("site", name(mujoco.mjtObj.mjOBJ_SITE, s)))
        jn = H.joint_names(side)
        self.jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_human_hand/{n}") for n in jn]
        assert min(self.jid) >= 0 and all(t[1] >= 0 for t in self.targets)
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jid]); self.dadr = np.array([self.m.jnt_dofadr[j] for j in self.jid])
        self.lo = np.array([self.m.jnt_range[j][0] for j in self.jid]); self.hi = np.array([self.m.jnt_range[j][1] for j in self.jid])
        self.limited = np.array([self.m.jnt_limited[j] for j in self.jid], bool)

    def points(self):
        return np.array([self.d.xpos[i] if k == "body" else self.d.site_xpos[i] for k, i in self.targets])

    def solve(self, Y, iters=30, lam=1e-3, w=None):
        """Move this hand's joints so its keypoints match Y (21, 3) (NaN = unknown). Returns per-point error."""
        ok = np.isfinite(Y[:, 0]); w = np.ones(21) if w is None else w
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for it in range(iters):
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            P = self.points(); r = (Y - P)[ok] * w[ok, None]
            J = []
            for (k, i), o in zip(self.targets, ok):
                if not o:
                    continue
                if k == "body":
                    mujoco.mj_jacBody(self.m, self.d, jp, jr, i)
                else:
                    mujoco.mj_jacSite(self.m, self.d, jp, jr, i)
                J.append(jp[:, self.dadr].copy())
            J = np.concatenate(J) * np.repeat(w[ok], 3)[:, None]; r = r.ravel()
            dq = np.linalg.solve(J.T @ J + lam * np.eye(len(self.dadr)), J.T @ r)
            q = self.d.qpos[self.qadr] + dq
            q = np.where(self.limited, np.clip(q, self.lo, self.hi), q)
            self.d.qpos[self.qadr] = q
            if np.abs(dq).max() < 1e-5:
                break
        mujoco.mj_kinematics(self.m, self.d)
        return np.linalg.norm(self.points() - Y, axis=-1)


def fit(X, every=1):
    """X (n, 2, 21, 3) [left, right]. Returns dict(qpos, err, rest_lh, rest_rh, joint names)."""
    n = len(X)
    mirror = np.array([1, -1, 1.0])
    Lr = bone_lengths(X[:, 1]); Ll = bone_lengths(X[:, 0])
    rest_rh = rest_from_lengths(Lr); rest_lh = rest_from_lengths(Ll)   # hand_xml mirrors the left hand itself
    # start the hands near their first seen wrist position
    phys, root, hands = scene.physics(rest_rh=rest_rh, rest_lh=rest_lh)
    iks = {0: HandIK(phys, "lh"), 1: HandIK(phys, "rh")}
    qpos = np.zeros((n, phys.model.nq)); err = np.full((n, 2, 21), np.nan)
    for t in range(0, n, every):
        for h in (0, 1):
            Y = X[t, h]
            if np.isfinite(Y[:, 0]).sum() < 6:
                continue
            e = iks[h].solve(Y, iters=60 if t == 0 else 20)
            err[t, h] = np.where(np.isfinite(Y[:, 0]), e, np.nan)
        qpos[t] = phys.data.qpos.copy()
    return dict(qpos=qpos, err=err, rest_rh=rest_rh, rest_lh=rest_lh, mirror=mirror)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tri"); ap.add_argument("out"); a = ap.parse_args()
    X = np.load(a.tri)["X"]
    r = fit(X)
    np.savez_compressed(a.out, **r)
    print(json.dumps(dict(frames=len(X), err_median_mm=float(np.nanmedian(r["err"]) * 1000),
                          err_p95_mm=float(np.nanpercentile(r["err"], 95) * 1000))))


if __name__ == "__main__":
    main()
