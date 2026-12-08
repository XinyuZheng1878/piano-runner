"""Hand-shape features that do not depend on where the hand is: finger joints, their change, and fingertips in the
palm's own frame (scaled by palm width). Used by the --disc-relative discriminator and the hand-likeness score, with
the same function for robot rollouts and Shadow-retargeted human takes.

Input is the FB obs layout (fb/piano_env.py): cols 0:52 joint pos [lh 26 | rh 26] (hand.joints order: WRJ2, WRJ1,
22 finger joints, forearm_tx, forearm_ty), cols 52:104 = per-step joint change * 10. Only the 22 finger joints of each
hand are read: wrist, forearm slide / lift, keys, sustain, fingertip world positions and actions are never seen, so
the features are unchanged by any move of the hand as a whole (checked against MuJoCo in test_hand_fk.py).

Fingertips come from forward kinematics palm -> fingertip site built from the MuJoCo model (all finger joints are
hinges at their body origin), batched in torch.
"""
import numpy as np
import torch

FINGER = slice(2, 24)          # the 22 finger joints inside one hand's 26 (WRJ2, WRJ1 first; forearm_tx/ty last)
N_FEAT = 2 * (22 + 22 + 15 + 15)


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def hand_chains(physics, hand):
    """-> dict: chains = per fingertip (th, ff, mf, rf, lf) list of (pos, rotmat, axis or None, finger-joint index),
    tip = site pos in its body, palm_width (m). Read from the compiled model of one hand."""
    m = physics.model
    jidx = {}
    for i, j in enumerate(hand.joints):
        jidx[int(physics.bind(j).element_id)] = i - FINGER.start
    palm = None
    for j in hand.joints:
        if j.name.endswith("WRJ1"):
            palm = int(m.jnt_bodyid[physics.bind(j).element_id])
    assert palm is not None, "no WRJ1 joint"
    chains, tips = [], []
    for s in hand.fingertip_sites:
        sid = int(physics.bind(s).element_id); b = int(m.site_bodyid[sid]); path = []
        while b != palm:
            js = [k for k in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
            assert len(js) <= 1 and all(m.jnt_type[k] == 3 and np.allclose(m.jnt_pos[k], 0) for k in js), \
                "finger bodies must have at most one hinge at the body origin"
            path.append((m.body_pos[b].copy(), _quat_mat(m.body_quat[b]),
                         m.jnt_axis[js[0]].copy() if js else None, jidx[js[0]] if js else None))
            b = int(m.body_parentid[b])
            assert b != 0, "fingertip site not below the palm"
        chains.append(path[::-1]); tips.append(m.site_pos[sid].copy())
    name = lambda b: m.id2name(b, "body")
    knuckle = {k: next(b for b in range(m.nbody) if name(b) and name(b).endswith(k) and _below(m, b, palm))
               for k in ("ffknuckle", "lfknuckle")}
    pw = float(np.linalg.norm(_rest_pos(m, knuckle["ffknuckle"], palm) - _rest_pos(m, knuckle["lfknuckle"], palm)))
    return dict(chains=chains, tips=tips, palm_width=pw)


def _below(m, b, top):
    while b not in (0, top):
        b = int(m.body_parentid[b])
    return b == top


def _rest_pos(m, b, palm):
    """body origin in the palm frame with all joints at 0."""
    p, R = np.zeros(3), np.eye(3); path = []
    while b != palm:
        path.append(b); b = int(m.body_parentid[b])
    for c in path[::-1]:
        p = p + R @ m.body_pos[c]; R = R @ _quat_mat(m.body_quat[c])
    return p


class HandFK:
    """palm-frame fingertips of both hands from finger joints, batched (torch). The 10 finger chains are padded to one
    length and stepped together (a padded step has no joint and zero offset), constants live on the device."""

    def __init__(self, physics, hands_lh_rh, device="cpu"):
        self.h = [hand_chains(physics, h) for h in hands_lh_rh]
        self.device = device
        chains = [c for H in self.h for c in H["chains"]]                     # 10 = lh th..lf, rh th..lf
        L = max(len(c) for c in chains); n = len(chains)
        pos, rot, axis, jx = np.zeros((n, L, 3)), np.tile(np.eye(3), (n, L, 1, 1)), np.zeros((n, L, 3)), np.zeros((n, L), int)
        has = np.zeros((n, L))
        for c, ch in enumerate(chains):
            h = c // 5
            for l, (p_, R_, ax, ji) in enumerate(ch):
                pos[c, l], rot[c, l] = p_, R_
                if ax is not None:
                    axis[c, l], jx[c, l], has[c, l] = ax, 22 * h + ji, 1.0
        tip = np.array([t for H in self.h for t in H["tips"]]); pw = np.repeat([H["palm_width"] for H in self.h], 5)
        f = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)
        self.c = dict(pos=f(pos), rot=f(rot), axis=f(axis), jx=torch.as_tensor(jx, device=device), has=f(has), tip=f(tip),
                      pw=f(pw), L=L)
        a = self.c["axis"]; K = torch.zeros(n, L, 3, 3, dtype=torch.float64, device=device)
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -a[..., 2], a[..., 1], a[..., 2]
        K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -a[..., 0], -a[..., 1], a[..., 0]
        self.c["K"], self.c["K2"] = K, K @ K
        self._cast = {}

    def tips_all(self, q44):
        """q44 (n, 44) finger joints [lh 22 | rh 22] -> (n, 10, 3) fingertips (lh th..lf, rh th..lf) in their palm
        frame / palm width."""
        c = self.c; n = q44.shape[0]; dt = q44.dtype
        if dt not in self._cast:                                               # constants per dtype, made once
            self._cast[dt] = {k: (v.to(dt) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in c.items()}
        cc = self._cast[dt]
        ang = q44[:, cc["jx"]] * cc["has"]                                     # (n, 10, L)
        p = torch.zeros(n, 10, 3, dtype=dt, device=q44.device)
        R = torch.eye(3, dtype=dt, device=q44.device).expand(n, 10, 3, 3)
        for l in range(c["L"]):
            p = p + (R @ cc["pos"][:, l, :, None]).squeeze(-1)
            s, co = torch.sin(ang[:, :, l])[..., None, None], torch.cos(ang[:, :, l])[..., None, None]
            Rj = torch.eye(3, dtype=dt, device=q44.device) + s * cc["K"][:, l] + (1 - co) * cc["K2"][:, l]
            R = R @ cc["rot"][:, l] @ Rj
        return (p + (R @ cc["tip"][:, :, None]).squeeze(-1)) / cc["pw"][:, None]

    def tips(self, qf, h):
        """qf (n, 22) finger joints of hand h (0 = lh, 1 = rh) -> (n, 5, 3)."""
        q = torch.zeros(qf.shape[0], 44, dtype=qf.dtype, device=qf.device); q[:, 22 * h:22 * h + 22] = qf
        return self.tips_all(q)[:, 5 * h:5 * h + 5]

    def features(self, obs):
        """obs (n, >=104) raw FB obs -> (n, N_FEAT): per hand [finger q 22, finger dq*10 22, palm tips 15,
        palm tip change *10 15], lh then rh."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device); n = obs.shape[0]
        q = torch.cat([obs[:, 2:24], obs[:, 28:50]], 1); dq = torch.cat([obs[:, 54:76], obs[:, 80:102]], 1)
        t2 = self.tips_all(torch.cat([q, q - dq / 10.0]))
        t, tp = t2[:n], t2[n:]; dt = (t - tp) * 10.0
        f = []
        for h in range(2):
            f += [q[:, 22 * h:22 * h + 22], dq[:, 22 * h:22 * h + 22], t[:, 5 * h:5 * h + 5].reshape(n, 15),
                  dt[:, 5 * h:5 * h + 5].reshape(n, 15)]
        return torch.cat(f, 1)

    @classmethod
    def from_env(cls, device="cpu"):
        import json
        from pathlib import Path
        import seg_env as E
        from fb.piano_env import FBView, WEIGHTS
        c = json.load(open(Path(__file__).resolve().parents[1] / "out/clips.json"))["clips"][0]
        env = E.make_seg_env([c], seed=0, weights=WEIGHTS); env.reset(); v = FBView(env); v.reset_view()
        out = cls(v.physics, [v.task.hands[1], v.task.hands[0]], device)
        env.close() if hasattr(env, "close") else None
        return out

    @staticmethod
    def names():
        out = []
        for hn in ("lh", "rh"):
            out += [f"{hn}_q{i}" for i in range(22)] + [f"{hn}_dq{i}" for i in range(22)]
            out += [f"{hn}_tip_{f}_{c}" for f in "th ff mf rf lf".split() for c in "xyz"]
            out += [f"{hn}_dtip_{f}_{c}" for f in "th ff mf rf lf".split() for c in "xyz"]
        return out
