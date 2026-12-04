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


TIPS = [4, 8, 12, 16, 20]
FINGER_ORDER_KP = ["th", "ff", "mf", "rf", "lf"]                 # keypoint order of the five fingers
FINGER_KP = {f: [1 + 4 * i, 2 + 4 * i, 3 + 4 * i, 4 + 4 * i] for i, f in enumerate(FINGER_ORDER_KP)}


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
        self.m, self.d = physics.model.ptr, physics.data.ptr; self.side = side; self.rng = np.random.default_rng(0)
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

    def solve(self, Y, iters=30, lam=1e-3, w=None, ndof=None, sel=None):
        """Move this hand's joints so its keypoints match Y (21, 3) (NaN = unknown). Returns per-point error.
        ndof: only the first ndof joints move (6 = the wrist root alone); sel: only these joint indices move."""
        w = np.ones(21) if w is None else w; ok = np.isfinite(Y[:, 0]) & (w > 0)
        sel = np.arange(len(self.qadr))[:ndof] if sel is None else np.asarray(sel)
        cols = self.dadr[sel]; qa = self.qadr[sel]; lim = self.limited[sel]; lo, hi = self.lo[sel], self.hi[sel]
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for it in range(iters if ok.any() else 0):     # nothing to fit (e.g. wrist and knuckles unseen): keep the pose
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
                J.append(jp[:, cols].copy())
            J = np.concatenate(J) * np.repeat(w[ok], 3)[:, None]; r = r.ravel()
            dq = np.linalg.solve(J.T @ J + lam * np.eye(len(cols)), J.T @ r)
            q = self.d.qpos[qa] + dq
            q = np.where(lim, np.clip(q, lo, hi), q)
            self.d.qpos[qa] = q
            if np.abs(dq).max() < 1e-5:
                break
        mujoco.mj_kinematics(self.m, self.d)
        return np.linalg.norm(self.points() - Y, axis=-1)

    def refinger(self, Y, e, w, thr=0.008, starts=8):
        """A finger can sit in a wrong (twisted) pose that the gradient steps never leave.  For every finger whose tip
        is off by more than thr: solve that finger alone from several start poses and keep the best, then all joints."""
        names = H.joint_names(self.side); changed = False
        for fi, f in enumerate(FINGER_ORDER_KP):
            tip = TIPS[fi]
            if not np.isfinite(Y[tip, 0]) or e[tip] <= thr:
                continue
            sel = np.array([i for i, n in enumerate(names) if n.startswith(f"{self.side}_{f}_")])
            q0 = self.d.qpos[self.qadr[sel]].copy(); best = (e[tip], q0)
            lo, hi = self.lo[sel], self.hi[sel]
            for s in range(starts):
                self.d.qpos[self.qadr[sel]] = (0.0 * lo if s == 0 else (lo + hi) / 2 if s == 1 else lo + self.rng.random(len(sel)) * (hi - lo))
                wf = np.zeros(21); wf[FINGER_KP[f]] = 1.0; wf[tip] = 3.0
                ef = self.solve(Y, iters=30, w=wf, sel=sel)
                if ef[tip] < best[0]:
                    best = (ef[tip], self.d.qpos[self.qadr[sel]].copy())
            self.d.qpos[self.qadr[sel]] = best[1]; changed |= best[0] < e[tip]
        if changed:
            return self.solve(Y, iters=20, w=w), True
        mujoco.mj_kinematics(self.m, self.d)
        return e, False

    def restart(self, Y):
        """Fresh start (a warm start can sit in a wrong pose for the whole take): flat hand, the wrist root alone
        placed on the wrist and knuckles, then all joints."""
        self.d.qpos[self.qadr] = 0.0
        w = np.zeros(21); w[[0, 1, 5, 9, 13, 17]] = 1.0
        self.solve(Y, iters=40, w=w, ndof=6)
        return self.solve(Y, iters=60)


def fit(X, every=1, restart_mm=10.0, tip_w=3.0, iters=40, pressing=None, press_w=10.0, refinger=True):
    """X (n, 2, 21, 3) [left, right]. Returns dict(qpos, err, rest_lh, rest_rh, joint names).
    Fingertips weigh tip_w, tips pressing a key (pressing (n, 2, 5)) press_w; a hand far off is restarted from a flat
    hand, a finger far off is re-solved from several start poses (refinger)."""
    n = len(X)
    mirror = np.array([1, -1, 1.0])
    Lr = bone_lengths(X[:, 1]); Ll = bone_lengths(X[:, 0])
    rest_rh = rest_from_lengths(Lr); rest_lh = rest_from_lengths(Ll)   # hand_xml mirrors the left hand itself
    # start the hands near their first seen wrist position
    phys, root, hands = scene.physics(rest_rh=rest_rh, rest_lh=rest_lh)
    iks = {0: HandIK(phys, "lh"), 1: HandIK(phys, "rh")}
    qpos = np.zeros((n, phys.model.nq)); err = np.full((n, 2, 21), np.nan); restarts = [0, 0]; fixes = [0, 0]
    fresh = [True, True]                                  # a hand's first seen frame starts from a flat hand
    W = np.ones(21); W[[4, 8, 12, 16, 20]] = tip_w        # fingertips decide which keys sound
    for t in range(0, n, every):
        for h in (0, 1):
            Y = X[t, h]
            if np.isfinite(Y[:, 0]).sum() < 6:
                continue
            ik = iks[h]; seen = np.isfinite(Y[:, 0]); med = lambda e: float(np.median(e[seen]))
            Wt = W.copy()
            if pressing is not None:
                Wt[[4, 8, 12, 16, 20]] = np.where(pressing[t, h], press_w, Wt[[4, 8, 12, 16, 20]])
            e = ik.restart(Y) if fresh[h] else ik.solve(Y, iters=iters, w=Wt); fresh[h] = False
            if med(e) > restart_mm / 1000:          # stuck in a wrong pose: try a fresh start, keep the better one
                q_warm = phys.data.qpos[ik.qadr].copy(); e2 = ik.restart(Y)
                if med(e2) < med(e):
                    e = e2; restarts[h] += 1
                else:
                    phys.data.qpos[ik.qadr] = q_warm; mujoco.mj_kinematics(ik.m, ik.d)
            if refinger:
                e, ch = ik.refinger(Y, e, Wt); fixes[h] += ch
            err[t, h] = np.where(seen, e, np.nan)
        qpos[t] = phys.data.qpos.copy()
    return dict(qpos=qpos, err=err, rest_rh=rest_rh, rest_lh=rest_lh, mirror=mirror, restarts=np.array(restarts), finger_fixes=np.array(fixes))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tri"); ap.add_argument("out"); a = ap.parse_args()
    X = np.load(a.tri)["X"]
    r = fit(X)
    np.savez_compressed(a.out, **r)
    print(json.dumps(dict(frames=len(X), err_median_mm=float(np.nanmedian(r["err"]) * 1000),
                          err_p95_mm=float(np.nanpercentile(r["err"], 95) * 1000))))


if __name__ == "__main__":
    main()
