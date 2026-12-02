"""Ten-finger IK nominal controller for a seg_env clip (PianoMime-style base policy for residual RL).

Every control step, each hand gets five fingertip targets from the score + PIG fingering:
  * a finger whose note is sounding -> press point below the key's bottom (the position error gives the force)
  * a finger whose next note starts within WINDOW -> hover above that key, descending just before the onset
  * an idle finger -> only kept above the black-key tops (one-sided), xy free
then one damped-least-squares IK over forearm + wrist + finger joints solves all five at once.
Joint targets become actuator commands (J1+J2 of ff/mf/rf/lf share one tendon actuator J0); the forearm slide
gets a velocity lead to cancel its ~0.22 s lag. Output is the env's normalised action in [-1, 1].
"""
import numpy as np, mujoco

FING = ["th", "ff", "mf", "rf", "lf"]
SITE_MESH = 0.008          # fingertip site sits ~8 mm above the contact mesh bottom
IDLE_Z = 0.035 + SITE_MESH + 0.015
BLACK_TOP = 0.024


def chain_joints(side):
    js = ["forearm_tx", "forearm_ty", "WRJ2", "WRJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1"]
    for F in ("FF", "MF", "RF"):
        js += [f"{F}J4", f"{F}J3", f"{F}J2", f"{F}J1"]
    js += ["LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1"]
    return js


class HandIK:
    def __init__(self, physics, hand, side, cfg):
        self.ph, self.side, self.cfg = physics, side, cfg
        m = self.m = physics.model.ptr
        pre = f"{side}_shadow_hand/"
        jn = lambda j: pre + j if j.startswith("forearm") else pre + f"{side}_{j}"
        self.jnames = chain_joints(side)
        self.jid = [m.joint(jn(j)).id for j in self.jnames]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid]); self.dadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.lo = m.jnt_range[self.jid, 0]; self.hi = m.jnt_range[self.jid, 1]
        self.sites = [physics.bind(s).element_id for s in hand.fingertip_sites]
        names = [m.actuator(i).name for i in range(m.nu)]
        self.act = {}  # actuator index -> list of joint-chain indices summed
        for i, n in enumerate(names):
            if not n.startswith(pre):
                continue
            s = n[len(pre):].replace(f"{side}_A_", "")
            if s.endswith("J0"):
                self.act[i] = [self.jnames.index(s[:2] + "J1"), self.jnames.index(s[:2] + "J2")]
            else:
                self.act[i] = [self.jnames.index(s)]
        self.ftx = [i for i, ix in self.act.items() if self.jnames[ix[0]] in ("forearm_tx", "forearm_ty")]
        # tie J1/J2 increments of ff/mf/rf/lf (only their sum is actuated)
        red = [j for j in self.jnames if not (j.endswith("J1") and j[:2] in ("FF", "MF", "RF", "LF"))]
        self.T = np.zeros((len(self.jnames), len(red)))
        for c, j in enumerate(red):
            self.T[self.jnames.index(j), c] = 1
            if j.endswith("J2") and j[:2] in ("FF", "MF", "RF", "LF"):
                self.T[self.jnames.index(j[:2] + "J1"), c] = 1
        self.dd = mujoco.MjData(m); self.q = None; self.q_prev = None
        rr = []
        for j in red:
            if j.startswith("forearm"): rr.append(cfg["reg_arm"])
            elif j.startswith("WR") or j.endswith("J4") or j in ("LFJ5", "THJ5"): rr.append(cfg["reg_spread"])
            else: rr.append(cfg["ik_reg"])
        self.reg_red = np.array(rr)

    def solve(self, targets, iters=None):
        """targets: per finger None | ('pt', xyz, w) | ('zmin', z, w). Returns joint vector of the chain."""
        m, dd, cfg = self.m, self.dd, self.cfg
        dd.qpos[:] = self.ph.data.qpos
        if self.q is not None:
            dd.qpos[self.qadr] = self.q
        for _ in range(iters or cfg["ik_iters"]):
            mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
            rows, errs = [], []
            for f, tg in enumerate(targets):
                if tg is None:
                    continue
                s = self.sites[f]; J = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, J, None, s)
                Jc = J[:, self.dadr]; x = dd.site_xpos[s]
                kind, val, w = tg
                if kind == "pt":
                    rows.append(w * Jc); errs.append(w * (val - x))
                elif x[2] < val + 0.003:
                    rows.append(w * Jc[2:3]); errs.append(w * np.array([val + 0.006 - x[2]]))
            if not rows:
                break
            A = np.vstack(rows) @ self.T; e = np.concatenate(errs)
            # per-joint cost: the forearm slides are cheap, wrist / finger spread are expensive, so the hand
            # travels with the arm instead of reaching with the fingers; a pull toward the previous solution
            # (in the null space) keeps consecutive postures close
            R = np.diag(self.reg_red)
            dq = self.T @ np.linalg.solve(A.T @ A + R, A.T @ e)
            dd.qpos[self.qadr] = np.clip(dd.qpos[self.qadr] + 0.7 * dq, self.lo, self.hi)
        mujoco.mj_kinematics(m, dd)
        self.ik_xy = {f: dd.site_xpos[self.sites[f]].copy() for f in range(5)}
        self.q_prev = self.q; self.q = dd.qpos[self.qadr].copy()
        return self.q

    def ctrl(self, q, q_prev, dt):
        out = {}
        for i, ix in self.act.items():
            out[i] = float(sum(q[j] for j in ix))
        if q_prev is not None:
            for i in self.ftx:
                j = self.act[i][0]; out[i] += self.cfg["arm_lead"] * (q[j] - q_prev[j]) / dt
        return out


DEFAULT = dict(window=0.5, lead=0.05, desc=0.10, lift_h=0.012, hover_h=0.008, press_extra=0.012, release_early=0.0,
               x_white=0.05, x_black=0.03, ik_iters=25, ik_reg=1e-3, arm_lead=0.22, w_press=1.0, w_hover=0.6,
               w_idle=0.5, look=1.0, gate=0.0, reg_arm=1e-5, reg_spread=3e-2, ki=0.0, model_arm=False, fvel_w=0.002)


class IKNominal:
    """Call reset(env) after env.reset(); then act(env) -> normalised action for the next step."""

    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)

    def reset(self, gym_env):
        import seg_env as E
        from sim_snapshot import Snapshotter
        task = self.task = E.inner_task(gym_env); ph = self.ph = Snapshotter(gym_env).physics
        self.dt = task.control_timestep; cfg = self.cfg
        m = ph.model.ptr; self.lo, self.hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.hands = [HandIK(ph, task.hands[0], "rh", cfg), HandIK(ph, task.hands[1], "lh", cfg)]
        # key geometry: press point and top height
        self.keyinfo = {}
        for k in range(88):
            body = ph.bind(task.piano.keys[k]).element_id
            gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
            g = max(gids, key=lambda g: ph.data.geom_xpos[g][2] + m.geom_size[g][2])
            c = ph.data.geom_xpos[g].copy(); top = float(c[2] + m.geom_size[g][2]); black = top > BLACK_TOP
            j = task.piano.joints[k]; hinge_x = float(ph.bind(j).xanchor[0]); qmax = float(ph.bind(j).range[1])
            px = c[0] + (cfg["x_black"] if black else cfg["x_white"])
            travel = max(0.02, px - hinge_x) * np.tan(qmax)
            self.keyinfo[k] = dict(xy=np.array([px, c[1]]), top=top, travel=travel, black=black)
        # per finger (0-9): list of (key, t_on, t_off) in seconds from the per-step goal
        segs = {f: [] for f in range(10)}
        open_ = {}
        notes = task._notes
        for s in range(len(notes) + 1):
            cur = {(int(n.key), int(n.fingering)) for n in notes[s]} if s < len(notes) else set()
            for kf in list(open_):
                if kf not in cur:
                    segs[kf[1]].append((kf[0], open_.pop(kf) * self.dt, s * self.dt))
            for kf in cur:
                if kf not in open_ and 0 <= kf[1] < 10:
                    open_[kf] = s
        self.segs = {f: sorted(v, key=lambda x: x[1]) for f, v in segs.items()}
        self.step_i = 0; self.integ = {f: np.zeros(2) for f in range(10)}; self.integ_key = {f: None for f in range(10)}
        # forearm slides: exact ZOH tracking controller of the 2nd-order actuator+joint (no force limit)
        from scipy.linalg import expm
        M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, ph.data.ptr, M); self.fctl = {}
        for h in self.hands:
            for i in h.ftx:
                j = h.act[i][0]; dof = h.dadr[j]; mass = M[dof, dof] + m.dof_armature[dof]
                b, k = m.dof_damping[dof], m.actuator_gainprm[i, 0]
                A_ = np.array([[0, 1], [-k / mass, -b / mass]]); B_ = np.array([[0], [k / mass]])
                Mx = expm(np.block([[A_, B_], [np.zeros((1, 3))]]) * self.dt)
                self.fctl[i] = (Mx[:2, :2], Mx[:2, 2], np.diag([1.0, cfg["fvel_w"]]), h.qadr[j], h.dadr[j], j)
        for h in self.hands:
            h.q = None; h.q_prev = None

    def _target(self, f, t):
        cfg = self.cfg; segs = self.segs[f]
        for key, t0, t1 in segs:  # sounding now
            if t0 - cfg["lead"] <= t < t1 - cfg["lead"] - cfg["release_early"]:
                ki = self.keyinfo[key]
                return ("pt", np.array([*ki["xy"], ki["top"] - ki["travel"] - cfg["press_extra"] + SITE_MESH]), cfg["w_press"])
        nxt = [s for s in segs if s[1] - cfg["lead"] > t]
        prev = [s for s in segs if s[2] - cfg["lead"] <= t]
        if nxt and nxt[0][1] - t <= cfg["window"]:
            key, t0, _ = nxt[0]; ki = self.keyinfo[key]
            touch = ki["top"] + SITE_MESH + 0.002
            hi = max(ki["top"], 0.035) + SITE_MESH + cfg["lift_h"]
            dt_on = t0 - cfg["lead"] - t
            if dt_on < cfg["desc"]:
                z = touch + (hi - touch) * dt_on / cfg["desc"]
            else:
                z = hi
            return ("pt", np.array([*ki["xy"], z]), cfg["w_hover"])
        if prev and t - (prev[-1][2] - cfg["lead"]) < 0.15:  # just released: lift above the same key
            ki = self.keyinfo[prev[-1][0]]
            return ("pt", np.array([*ki["xy"], max(ki["top"], 0.035) + SITE_MESH + cfg["lift_h"]]), cfg["w_hover"])
        return ("zmin", IDLE_Z, cfg["w_idle"])

    def act(self):
        cfg = self.cfg; t = (self.step_i + cfg["look"]) * self.dt; self.step_i += 1
        ctrl = np.zeros(44)
        for h, side in zip(self.hands, (0, 1)):
            tg = [self._target(side * 5 + f, t) for f in range(5)]
            for f, g in enumerate(tg):  # integral xy correction of each fingertip target (reset on key change)
                gid = side * 5 + f
                if g is None or g[0] != "pt" or cfg["ki"] <= 0:
                    self.integ[gid] = np.zeros(2); self.integ_key[gid] = None; continue
                key = tuple(np.round(g[1][:2], 4))
                if self.integ_key[gid] != key:
                    self.integ[gid] = np.zeros(2); self.integ_key[gid] = key
                tip = self.ph.data.site_xpos[h.sites[f]]
                self.integ[gid] = np.clip(self.integ[gid] + cfg["ki"] * (g[1][:2] - tip[:2]), -0.03, 0.03)
                g[1][:2] = g[1][:2] + self.integ[gid]
            if cfg["gate"] > 0:  # only go down once the fingertip is over its key; else stay at travel height
                for f, g in enumerate(tg):
                    if g is None or g[0] != "pt":
                        continue
                    tip = self.ph.data.site_xpos[h.sites[f]]
                    if np.linalg.norm(tip[:2] - g[1][:2]) > cfg["gate"]:
                        g[1][2] = max(g[1][2], max(0.035, g[1][2]) + SITE_MESH + cfg["lift_h"])
            q = h.solve(tg)
            for i, v in h.ctrl(q, h.q_prev, self.dt).items():
                ctrl[i] = v
            if cfg["model_arm"]:
                d = self.ph.data
                for i in h.ftx:
                    Ad, Bd, W, qa, da, j = self.fctl[i]
                    x = np.array([d.qpos[qa], d.qvel[da]])
                    v_ref = 0.0 if h.q_prev is None else (q[j] - h.q_prev[j]) / self.dt
                    r = np.array([q[j], v_ref]) - Ad @ x
                    ctrl[i] = float(Bd @ W @ r / (Bd @ W @ Bd))
        ctrl = np.clip(ctrl, self.lo, self.hi)
        a = np.zeros(45, np.float32); a[:44] = 2 * (ctrl - self.lo) / (self.hi - self.lo) - 1
        a[44] = -1.0  # no sustain pedal
        return a


def run_clip(clip, episodes=1, seed=0, verbose=True, **cfg):
    import seg_env as E
    env = E.make_seg_env([clip], seed=seed, weights={"wrong_penalty": 0.0, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0},
                         finger_ahead=True)
    ctl = IKNominal(**cfg); res = []
    for ep in range(episodes):
        env.reset(); ctl.reset(env); task = E.inner_task(env); done = False; tp = fp = fn = 0
        while not done:
            want = task._goal_state[0][:-1] > 0.5
            _, r, te, tr, _ = env.step(ctl.act()); done = te or tr
            on = np.asarray(task.piano.activation, bool)
            tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res.append(dict(f1=round(2 * p * rc / max(p + rc, 1e-9), 4), tp=tp, fp=fp, fn=fn))
    return res


if __name__ == "__main__":
    import json, sys
    clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
    cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    for c in sys.argv[1].split(","):
        print(json.dumps(dict(clip=int(c), **run_clip(clips[int(c)], **cfg)[0])), flush=True)
