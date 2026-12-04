"""Remove physically impossible poses: a hand part inside a key that is not sounding.

The fitted pose comes from camera keypoints, which are a few mm off; on most frames some resting finger's distal
segment ends up 2-5 mm inside a silent key (a real finger cannot be there).  In physics that pushes the key down
and plays a note the person did not play.  Per frame, the finger joints (not the wrist) are moved the least amount
that puts every such part back on the key surface (`clear` above it).  Fingers keep resting on the keys; parts
on sounding keys, and the fingers playing a note, are left alone (that is the pressing).
"""
import numpy as np
import mujoco


def depenetrate(sim, Q, sounding, clear=0.0005, iters=12, lam=1e-4, pressing=None):
    """sim: replay.Sim; Q (n, nq) fitted qpos; sounding (n, 88) bool; pressing (n, 2, 5) bool [lh, rh] x [th..lf]:
    fingers that are playing a note keep their pose (only the other fingers are moved off silent keys).
    Returns corrected Q and per-frame max depth before (m)."""
    m, d = sim.m, sim.d
    key_of = {g: k for k, g in enumerate(sim.key_g)}
    fingers = []                     # dof / qpos addresses of finger joints (both hands; no wrist / root)
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if "_human_hand/" in nm and not any(nm.endswith(s) for s in ("_tx", "_ty", "_tz", "_rx", "_ry", "_rz")):
            fingers.append(j)
    dof = np.array([m.jnt_dofadr[j] for j in fingers]); qa = np.array([m.jnt_qposadr[j] for j in fingers])
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).split("/", 1)[1] for j in fingers]
    of = np.array([[n.startswith(f"{side}_{f}_") for n in names] for side in ("lh", "rh") for f in ("th", "ff", "mf", "rf", "lf")])
    lo, hi = m.jnt_range[fingers, 0], m.jnt_range[fingers, 1]; lim = m.jnt_limited[fingers].astype(bool)
    jacp = np.zeros((3, m.nv)); out = Q.copy(); before = np.zeros(len(Q))
    for t in range(len(Q)):
        d.qpos[:] = Q[t]; d.qpos[sim.key_q] = 0
        free = ~of[pressing[t].ravel()].any(0) if pressing is not None else np.ones(len(qa), bool)
        for it in range(iters):
            mujoco.mj_forward(m, d)
            rows, err = [], []
            for c in d.contact[:d.ncon]:
                k = key_of.get(c.geom1, key_of.get(c.geom2)); h = c.geom2 if c.geom1 in key_of else c.geom1
                if k is None or h in key_of or sounding[t, k] or c.dist >= clear:
                    continue
                if it == 0:
                    before[t] = max(before[t], -c.dist)
                # move the hand point at the contact along the contact normal, away from the key
                n = np.array(c.frame[:3]); n = n if c.geom1 in key_of else -n
                mujoco.mj_jac(m, d, jacp, None, c.pos, m.geom_bodyid[h])
                rows.append(n @ jacp[:, dof]); err.append(clear - c.dist)
            if not rows:
                break
            J = np.array(rows) * free; e = np.array(err)
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(e)), e)
            q = d.qpos[qa] + dq
            q[lim] = np.clip(q[lim], lo[lim], hi[lim]); d.qpos[qa] = q
        out[t, qa] = d.qpos[qa]
    return out, before


def hold_unseen(sim, Q, ok, min_seen=0.6):
    """Frames where a hand is poorly seen (fewer than min_seen of its 21 keypoints triangulated) keep that hand's
    previous pose instead of a guessed one (guesses there jump by up to 2 rad and destabilise the physics).
    ok (n, 2, 21) bool [left, right]. Returns corrected Q and the number of held frames per hand."""
    m = sim.m; Q = Q.copy(); held = [0, 0]
    for h, side in enumerate(("lh", "rh")):
        qa = np.array([m.jnt_qposadr[j] for j in range(m.njnt)
                       if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(f"{side}_human_hand/")])
        seen = ok[:, h].mean(1) >= min_seen
        first = int(np.argmax(seen)) if seen.any() else 0
        for t in range(len(Q)):
            if not seen[t] and t > first:
                Q[t, qa] = Q[t - 1, qa]; held[h] += 1
            elif not seen[t] and t < first:
                Q[t, qa] = Q[first, qa]; held[h] += 1
    return Q, held
