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


def _axis_rot(axis, ang):
    """batched Rodrigues: axis (3,), ang (n,) -> (n, 3, 3)."""
    a = torch.as_tensor(axis, dtype=ang.dtype, device=ang.device)
    K = torch.zeros(3, 3, dtype=ang.dtype, device=ang.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -a[2], a[1], a[2], -a[0], -a[1], a[0]
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, dtype=ang.dtype, device=ang.device) + s * K + (1 - c) * (K @ K)


class HandFK:
    """palm-frame fingertips of both hands from finger joints, batched (torch)."""

    def __init__(self, physics, hands_lh_rh, device="cpu"):
        self.h = [hand_chains(physics, h) for h in hands_lh_rh]
        self.device = device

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

    def tips(self, qf, h):
        """qf (n, 22) finger joints of hand h (0 = lh, 1 = rh) -> (n, 5, 3) fingertips in the palm frame / palm width."""
        H = self.h[h]; n = qf.shape[0]; out = []
        for chain, tip in zip(H["chains"], H["tips"]):
            p = torch.zeros(n, 3, dtype=qf.dtype, device=qf.device)
            R = torch.eye(3, dtype=qf.dtype, device=qf.device).expand(n, 3, 3)
            for pos, rot, axis, ji in chain:
                p = p + R @ torch.as_tensor(pos, dtype=qf.dtype, device=qf.device)
                R = R @ torch.as_tensor(rot, dtype=qf.dtype, device=qf.device)
                if axis is not None:
                    R = R @ _axis_rot(axis, qf[:, ji])
            out.append(p + R @ torch.as_tensor(tip, dtype=qf.dtype, device=qf.device))
        return torch.stack(out, 1) / H["palm_width"]

    def features(self, obs):
        """obs (n, >=104) raw FB obs -> (n, N_FEAT): per hand [finger q 22, finger dq*10 22, palm tips 15,
        palm tip change *10 15], lh then rh."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        f = []
        for h in range(2):
            q = obs[:, 26 * h:26 * h + 26][:, FINGER]; dq = obs[:, 52 + 26 * h:52 + 26 * h + 26][:, FINGER]
            t = self.tips(q, h); tp = self.tips(q - dq / 10.0, h)
            f += [q, dq, t.reshape(-1, 15), ((t - tp) * 10.0).reshape(-1, 15)]
        return torch.cat(f, 1)

    @staticmethod
    def names():
        out = []
        for hn in ("lh", "rh"):
            out += [f"{hn}_q{i}" for i in range(22)] + [f"{hn}_dq{i}" for i in range(22)]
            out += [f"{hn}_tip_{f}_{c}" for f in "th ff mf rf lf".split() for c in "xyz"]
            out += [f"{hn}_dtip_{f}_{c}" for f in "th ff mf rf lf".split() for c in "xyz"]
        return out
