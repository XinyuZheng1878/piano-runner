"""Give a human take (Shadow retarget from human-hand/recon/to_shadow.py) real actions by playing it in the FB env.

Every Shadow actuator is a position servo on one joint (or on J1+J2 for the coupled finger tips), so the retargeted pose
of the next frame, written in actuator space, is a valid 45-d action. Played in the same seg_env FB trains in, starting
each 8 s episode from the take's first pose, it gives a record_expert.py-format file (obs, act, score, next_obs,
next_score, ach, ep, f1) whose obs / ach are what the env really did; score is the take's MIDI.

usage: python fb/track_human.py <shadow.npz> <out.npz> [--press 0.0] [--lead 1]
"""
import argparse, json
from pathlib import Path
import numpy as np
import seg_env as E
from fb.piano_env import FBView, WEIGHTS, N_KEYS, LOOK, OBS_DIM

ACT_DIM = 45


class Mapper:
    """hand joint pose (26 per hand, hand.joints order) <-> canonical action (rh 22, lh 22, sustain)."""

    def __init__(self, view):
        ph = view.physics; m = ph.model
        self.rows, self.lo, self.hi = [], [], []
        for h in view.task.hands:                       # rh, lh = action order
            jid = {int(ph.bind(j).element_id): i for i, j in enumerate(h.joints)}
            M = np.zeros((len(h.actuators), len(h.joints)))
            for r, a in enumerate(h.actuators):
                i = ph.bind(a).element_id; tid = m.actuator_trnid[i, 0]
                if m.actuator_trntype[i] == 0:
                    M[r, jid[tid]] = 1
                else:
                    for w in range(m.tendon_adr[tid], m.tendon_adr[tid] + m.tendon_num[tid]):
                        M[r, jid[m.wrap_objid[w]]] = m.wrap_prm[w]
                self.lo.append(m.actuator_ctrlrange[i, 0]); self.hi.append(m.actuator_ctrlrange[i, 1])
            self.rows.append(M)
        self.lo, self.hi = np.array(self.lo), np.array(self.hi)

    def ctrl(self, q52):
        """q52 = [lh 26 | rh 26] (FB obs order) -> actuator targets (rh 22, lh 22)."""
        return np.concatenate([self.rows[0] @ q52[26:], self.rows[1] @ q52[:26]])

    def action(self, q52, extra=0.0):
        """-> canonical action, sustain off; extra = offset added to the actuator targets."""
        ctrl = self.ctrl(q52) + extra
        a = 2 * (ctrl - self.lo) / (self.hi - self.lo) - 1
        return np.r_[np.clip(a, -1, 1), -1.0].astype(np.float32)


class Presser:
    """Closed-loop fingertip IK each step: the retargeted tips (y, rough x, height) are the default targets; for every
    key the MIDI wants sounding next step, the nearest free retargeted fingertip goes to that key's centre line and
    `press` metres below its top; idle fingertips are held at least `lift` above the white key tops."""

    def __init__(self, view, press=0.012, lift=0.012, iters=30):
        import mujoco
        self.mj = mujoco; ph = view.physics; self.view = view
        self.press, self.lift, self.iters = press, lift, iters
        p = view.task.piano; g = [ph.bind(x) for x in p._key_geoms]
        self.ky = np.array([x.xpos[1] for x in g]); self.kx = np.array([x.xpos[0] for x in g])
        self.khx = np.array([x.size[0] for x in g]); self.ktop = np.array([x.xpos[2] + x.size[2] for x in g])
        self.white_top = self.ktop.min()
        self.hands = []
        for h in (view.task.hands[1], view.task.hands[0]):            # lh, rh = q52 order
            b = ph.bind(h.joints)
            self.hands.append(dict(qadr=np.array(b.qposadr), dadr=np.array(b.dofadr), lo=np.array(b.range)[:, 0],
                                   hi=np.array(b.range)[:, 1], sites=[ph.bind(s).element_id for s in h.fingertip_sites]))
        self.r_tip = None

    def targets(self, tips, want):
        """tips (2, 5, 3) retargeted tips [lh, rh]; want (88,) bool -> targets (2, 5, 3), weights (2, 5)."""
        T = tips.copy(); W = np.ones((2, 5)); flat = T.reshape(10, 3)
        rest = self.white_top + self.r_tip + self.lift
        flat[:, 2] = np.maximum(flat[:, 2], rest)
        used = set()
        for k in np.where(want)[0]:
            order = np.argsort(np.abs(tips.reshape(10, 3)[:, 1] - self.ky[k]))
            f = next((int(i) for i in order if int(i) not in used), None)
            if f is None:
                break
            used.add(f)
            x = np.clip(tips.reshape(10, 3)[f, 0], self.kx[k] - 0.6 * self.khx[k], self.kx[k] + 0.85 * self.khx[k])
            flat[f] = [x, self.ky[k], self.ktop[k] + self.r_tip - self.press]
            W.reshape(10)[f] = 10.0
        return flat.reshape(2, 5, 3), W

    def solve(self, q52_now, q52_ref, T, W):
        mj = self.mj; ph = self.view.physics          # physics is rebuilt on reset: always take the current one
        m = ph.model.ptr; d = mj.MjData(m); d.qpos[:] = ph.data.qpos
        out = q52_now.copy()
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        for h, H in enumerate(self.hands):
            d.qpos[H["qadr"]] = q52_now[26 * h:26 * h + 26]
        for _ in range(self.iters):
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            for h, H in enumerate(self.hands):
                r, J = [], []
                for f, s in enumerate(H["sites"]):
                    w = np.sqrt(W[h, f]) * (np.array([0.3, 1, 1]) if W[h, f] == 1 else np.ones(3))
                    r.append((T[h, f] - d.site_xpos[s]) * w)
                    mj.mj_jacSite(m, d, jp, jr, s); J.append(jp[:, H["dadr"]] * w[:, None])
                r = np.concatenate(r); J = np.concatenate(J); q = d.qpos[H["qadr"]]
                A = J.T @ J + 3e-3 * np.eye(len(q)); b = J.T @ r + 1e-3 * (q52_ref[26 * h:26 * h + 26] - q)
                d.qpos[H["qadr"]] = np.clip(q + np.linalg.solve(A, b), H["lo"], H["hi"])
        for h, H in enumerate(self.hands):
            out[26 * h:26 * h + 26] = d.qpos[H["qadr"]]
        return out


def set_pose(view, q52):
    ph = view.physics
    for h, q in zip(view.task.hands, (q52[26:], q52[:26])):
        b = ph.bind(h.joints); b.qpos = q; b.qvel = 0
    ph.forward()


def first_obs(view, q52):
    ph = view.physics
    tips = np.concatenate([ph.bind(s).xpos for s in view.sites])
    keys = np.asarray(view.task.piano.normalized_state, np.float32) if hasattr(view.task.piano, "normalized_state") \
        else np.zeros(N_KEYS, np.float32)
    view.prev_q = q52.astype(np.float32).copy()
    return np.concatenate([q52, np.zeros(52), keys, [0.0], tips, np.zeros(ACT_DIM)]).astype(np.float32)


def window(midi, t):
    """(LOOK, 88): frame k = keys that must sound after k+1 steps from row t."""
    out = np.zeros((LOOK, N_KEYS), np.uint8); n = len(midi)
    for k in range(LOOK):
        if t + 1 + k < n:
            out[k] = midi[t + 1 + k]
    return out


def play(env, view, mp, q, midi, lead=1, tips=None, pr=None, ki=0.0):
    """one episode: q (n, 52) poses, midi (n, 88), tips (n, 2, 5, 3) retargeted tips [lh, rh]. With a Presser the
    action is the closed-loop press IK, else the retargeted pose. Returns per-step arrays and (tp, fp, fn) vs MIDI."""
    env.reset(); view.reset_view(); set_pose(view, q[0]); o = first_obs(view, q[0])
    R = {k: [] for k in ("obs", "next_obs", "act", "ach", "score", "next_score")}
    tp = fp = fn = 0; n = len(q); I = np.zeros(len(mp.lo)); span = mp.hi - mp.lo
    for t in range(n - 1):
        j = min(t + lead, n - 1)
        qt = q[j] if pr is None else pr.solve(o[:52].astype(np.float64), q[j], *pr.targets(tips[j], midi[j]))
        if ki > 0:   # integral term: push each servo until its joint really gets where it was sent
            I = np.clip(I + ki * (mp.ctrl(qt) - mp.ctrl(o[:52].astype(np.float64))), -0.3 * span, 0.3 * span)
        act = mp.action(qt, I)
        full, _, te, tr, _ = env.step(act)
        o2, ach, _ = view(full)
        want = midi[t + 1] > 0; on = ach > 0.5
        tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
        R["obs"].append(o); R["next_obs"].append(o2); R["act"].append(act); R["ach"].append(ach.astype(np.uint8))
        R["score"].append(window(midi, t)); R["next_score"].append(window(midi, t + 1)); o = o2
        if te or tr:
            break
    return {k: np.array(v) for k, v in R.items()}, (tp, fp, fn)


def f1(tp, fp, fn):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--mode", default="press", choices=["press", "pose"])
    ap.add_argument("--press", type=float, default=0.012); ap.add_argument("--lift", type=float, default=0.012)
    ap.add_argument("--max-eps", type=int, default=0); ap.add_argument("--ki", type=float, default=0.5)
    ap.add_argument("--r-tip", type=float, default=None)
    a = ap.parse_args()
    d = np.load(a.src); q = d["q"] if "q" in d.files else d["obs"][:, :52]; midi = d["ach"] > 0; ep = d["ep"]
    tips = d["obs"][:, 193:223].reshape(-1, 2, 5, 3)[:, ::-1]          # obs order rh, lh -> [lh, rh]
    c = json.load(open(Path(__file__).resolve().parents[1] / "out/clips.json"))["clips"][0]
    env = E.make_seg_env([c], seed=0, weights=WEIGHTS, finger_ahead=True); env.reset()
    view = FBView(env); view.reset_view(); mp = Mapper(view)
    pr = None
    if a.mode == "press":
        pr = Presser(view, a.press, a.lift)
        # tip site height above a white key it rests on: the retarget's typical tip height
        pr.r_tip = a.r_tip if a.r_tip is not None else float(np.median(tips[..., 2]) - pr.white_top)
    out = {k: [] for k in ("obs", "next_obs", "act", "ach", "score", "next_score", "ep")}; F1 = []; tot = np.zeros(3)
    for e in np.unique(ep):
        ix = np.where(ep == e)[0]
        if len(ix) < 20:
            continue
        if a.max_eps and len(F1) >= a.max_eps:
            break
        R, st = play(env, view, mp, q[ix], midi[ix], a.lead, tips[ix], pr, a.ki)
        for k in R:
            out[k].append(R[k])
        out["ep"].append(np.full(len(R["obs"]), len(F1), np.int32)); F1.append(f1(*st)); tot += st
        print(json.dumps(dict(ep=int(e), steps=len(R["obs"]), f1=round(F1[-1], 4), notes=int(st[0] + st[2]))), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.concatenate(v) for k, v in out.items()}, f1=np.array(F1),
                        f1_take=f1(*tot), src=str(a.src))
    print(json.dumps(dict(take=str(a.src), f1_take=round(f1(*tot), 4), episodes=len(F1))), flush=True)


if __name__ == "__main__":
    main()
