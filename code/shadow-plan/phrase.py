"""Whole-phrase planner for the Shadow hands (OmniPiano / RoboPianist sim), built on controller-baseline/ik_nominal.py.

ik_nominal re-solves one IK per step for "where should the fingertips be now"; the forearm slide (M 3.8 kg, b 67,
kp 300: ~0.2 s lag) cannot follow that, so fingers arrive late or off the key. Here, at reset, per hand:
  1. every note (PIG finger f on key k over [t0, t1)) allows the forearm slide only the interval
     key_y - off_f +- reach_f during [t0 - prep, t1): off_f is the finger's sideways offset from the slide;
  2. one bounded least-squares over the whole clip picks the slide trajectory: inside all intervals, smooth
     (2nd differences), near interval centres (margin for the fingers);
  3. every step, a preview controller on the exact linear slide model (state x, v; zero-order hold) picks the slide
     command that tracks the planned trajectory over the next H steps from the measured state;
  4. wrist + finger IK (ik_nominal targets) with the slide fixed at its predicted next position.
Same interface as IKNominal: reset(env) after env.reset(); act() -> normalised action.
"""
import numpy as np, mujoco
from scipy.linalg import expm
from scipy.optimize import lsq_linear
from scipy import sparse
from ik_nominal import IKNominal, DEFAULT as NOM_DEFAULT

DEFAULT = dict(NOM_DEFAULT, lead=0.0, press_extra=0.02, desc=0.05, reach=0.012, reach_th=0.02, prep=0.15, w_smooth=1.0, w_centre=1e-3, H=10, lam_u=1e-4,
               fix_ty=True, conflict="centre", calib=True, ty=0.03)


class PhrasePlanner(IKNominal):
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)

    def reset(self, gym_env):
        super().reset(gym_env)
        cfg, dt, ph, m = self.cfg, self.dt, self.ph, self.ph.model.ptr
        T = len(self.task._notes) + 2
        self.plan, self.model, self.info = [], [], {}
        for side, h in enumerate(self.hands):
            jtx, jty = h.jnames.index("forearm_tx"), h.jnames.index("forearm_ty")
            tx0 = float(ph.data.qpos[h.qadr[jtx]])
            off = self._calibrate(h, jtx) if cfg["calib"] else np.array([ph.data.site_xpos[s][1] for s in h.sites]) - tx0
            lo_r, hi_r = h.lo[jtx], h.hi[jtx]
            lo, hi = np.full(T, lo_r), np.full(T, hi_r)
            centre_sum, centre_n = np.zeros(T), np.zeros(T)
            conflicts = 0
            for f in range(5):
                r = cfg["reach_th"] if f == 0 else cfg["reach"]
                for key, t_on, t_off in self.segs[side * 5 + f]:
                    c = self.keyinfo[key]["xy"][1] - off[f]
                    a = max(0, int(np.floor((t_on - cfg["prep"]) / dt))); b = min(T, int(np.ceil(t_off / dt)) + 1)
                    for t in range(a, b):
                        nl, nh = max(lo[t], c - r), min(hi[t], c + r)
                        if nl > nh:  # conflicting notes: keep the earlier interval, count it
                            conflicts += 1; continue
                        lo[t], hi[t] = nl, nh
                    centre_sum[a:b] += c; centre_n[a:b] += 1
            # bounded least squares: smooth trajectory, near centres, inside [lo, hi]
            D2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(T - 2, T)) * cfg["w_smooth"]
            has = centre_n > 0
            Wc = sparse.diags(np.where(has, cfg["w_centre"], 1e-6))
            cen = np.where(has, centre_sum / np.maximum(centre_n, 1), tx0)
            A = sparse.vstack([D2, Wc, sparse.csr_matrix(([1e2], ([0], [0])), shape=(1, T))]).tocsr()
            bvec = np.r_[np.zeros(T - 2), Wc @ cen, [1e2 * tx0]]
            lo2, hi2 = lo.copy(), hi.copy(); lo2[0], hi2[0] = min(lo2[0], tx0), max(hi2[0], tx0)
            sol = lsq_linear(A, bvec, bounds=(lo2, hi2 + 1e-9), lsmr_tol="auto", max_iter=2000)
            self.plan.append(sol.x)
            self.info[f"side{side}_conflicts"] = conflicts
            # exact ZOH model of the slide: mass (+armature), damping, position servo kp
            M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, ph.data.ptr, M)
            mods = {}
            for j in (jtx, jty):
                dof = h.dadr[j]; act = next(i for i in h.ftx if h.act[i][0] == j)
                mass = M[dof, dof] + m.dof_armature[dof]; b_, k_ = m.dof_damping[dof], m.actuator_gainprm[act, 0]
                Ac = np.array([[0, 1], [-k_ / mass, -b_ / mass]]); Bc = np.array([[0], [k_ / mass]])
                X = expm(np.block([[Ac, Bc], [np.zeros((1, 3))]]) * dt)
                mods[j] = (X[:2, :2], X[:2, 2], act)
            self.model.append(dict(mods=mods, jtx=jtx, jty=jty, ty0=float(ph.data.qpos[h.qadr[jty]]) if cfg["ty"] is None else cfg["ty"]))
        self.step_k = 0

    def _calibrate(self, h, jtx):
        """per finger: fingertip y minus slide position when that finger alone presses a white key near the hand
        (the IK chooses the slide); the thumb's pressing offset differs a lot from its rest offset"""
        d = self.ph.data
        y0 = np.array([d.site_xpos[s][1] for s in h.sites]).mean()
        whites = [k for k, ki in self.keyinfo.items() if not ki["black"]]
        key = min(whites, key=lambda k: abs(self.keyinfo[k]["xy"][1] - y0))
        ki = self.keyinfo[key]; press = np.array([*ki["xy"], ki["top"] - ki["travel"] - self.cfg["press_extra"] + 0.008])
        off = []
        for f in range(5):
            h.q = None; h.q_prev = None
            tg = [("pt", press.copy(), 1.0) if g == f else ("zmin", 0.035 + 0.008 + 0.015, 0.5) for g in range(5)]
            q = h.solve(tg, iters=200)
            off.append(h.ik_xy[f][1] - q[jtx])
        h.q = None; h.q_prev = None
        return np.array(off)

    def _preview(self, Ad, Bd, x, ref):
        """u_0..u_{H-1} minimising sum (pos_{i+1} - ref_i)^2 + lam * sum du^2 from state x; returns u_0, predicted pos_1"""
        H = len(ref); lam = self.cfg["lam_u"]
        G = np.zeros((H, H)); f = np.zeros(H); P = np.eye(2)
        for i in range(H):
            P = Ad @ P if i else Ad
            f[i] = (P @ x)[0]
            for j in range(i + 1):
                G[i, j] = (np.linalg.matrix_power(Ad, i - j) @ Bd)[0]
        Dm = np.eye(H) - np.eye(H, k=-1)
        u = np.linalg.solve(G.T @ G + lam * Dm.T @ Dm, G.T @ (ref - f))
        return float(u[0]), float((Ad @ x + Bd * u[0])[0])

    def act(self):
        cfg = self.cfg; k = self.step_k; self.step_k += 1
        d = self.ph.data
        slide_ctrl = {}
        for side, h in enumerate(self.hands):
            md = self.model[side]; plan = self.plan[side]
            Ad, Bd, act = md["mods"][md["jtx"]]
            j = md["jtx"]; x = np.array([d.qpos[h.qadr[j]], d.qvel[h.dadr[j]]])
            ref = plan[np.clip(np.arange(k + 1, k + 1 + cfg["H"]), 0, len(plan) - 1)]
            u, pred = self._preview(Ad, Bd, x, ref)
            slide_ctrl[act] = u
            # pin the slide in the IK at its predicted next position (and the height at its start value)
            if h.q is None:
                h.q = d.qpos[h.qadr].copy()
            h.q[j] = pred
            if cfg["fix_ty"]:
                h.q[md["jty"]] = md["ty0"]
            h.reg_red_saved = getattr(h, "reg_red_saved", h.reg_red.copy())
            rr = h.reg_red_saved.copy()
            red_names = [n for n in h.jnames if not (n.endswith("J1") and n[:2] in ("FF", "MF", "RF", "LF"))]
            for n in ("forearm_tx",) + (("forearm_ty",) if cfg["fix_ty"] else ()):
                rr[red_names.index(n)] = 1e6
            h.reg_red = rr
        # the nominal step (targets, IK, finger commands); then overwrite the slide commands
        a = super().act()
        lo, hi = self.lo, self.hi
        for side, h in enumerate(self.hands):
            md = self.model[side]
            for jn, val in ((md["jtx"], slide_ctrl[md["mods"][md["jtx"]][2]]),) + (((md["jty"], md["ty0"]),) if cfg["fix_ty"] else ()):
                act = md["mods"][jn][2]
                c = np.clip(val, lo[act], hi[act]); a[act] = 2 * (c - lo[act]) / (hi[act] - lo[act]) - 1
        return a
