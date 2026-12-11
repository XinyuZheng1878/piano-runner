"""phrase6: phrase3 with an IK-chosen rail plan and closed-loop corrections (Shadow hands, OmniPiano sim).

Plan audit (plan_audit.py, joints driven exactly along the plan): half of the "cannot reach" frames were reachable
with the rail elsewhere; the press pose stayed ~9 mm above the press point. Here:
  rail_ik   the rail reference is, per step, the rail an IK with the rail free picks for that step's fingertip
            targets (warm-started step to step), smoothed by one least squares (w_track toward it, w_smooth);
            the preview controller tracks it as before (it sees the next H steps, so it starts moving early)
  kd        key feedback: while a finger's note is due and its key is not at the bottom, that finger's press
            point goes kd lower per step (up to kd_max); reset when the finger's note changes
  ktip      fingertip feedback: the press / hover point is shifted by an integral of (target - measured tip) in xy
            (ktip per step, at most ktip_max), reset when the finger's note changes
"""
import numpy as np, mujoco
from scipy import sparse
from scipy.optimize import lsq_linear
from phrase3 import Phrase3, DEFAULT as P3_DEFAULT

DEFAULT = dict(P3_DEFAULT, rail_band=0.012, rail_ik=True, rail_iters=60, w_track=1.0, hand_gap=0.16, bias_max=0.03, ik_actual=0.0, w_smooth6=3.0, kd=0.0, kd_max=0.015, ktip=0.0, ktip_max=0.015)


class Phrase6(Phrase3):
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)

    def reset(self, gym_env):
        super().reset(gym_env)
        self.dI = np.zeros(10); self.xyI = np.zeros((10, 2)); self.note_id = [None] * 10
        if self.cfg["rail_ik"]:
            self._rail_plan()

    def _rail_plan(self):
        cfg, dt = self.cfg, self.dt
        T = len(self.plan[0]); hp = []
        for side, h in enumerate(self.hands):
            m = h.m; dd = mujoco.MjData(m); dd.qpos[:] = self.ph.data.qpos
            red = [n for n in h.jnames if not (n.endswith("J1") and n[:2] in ("FF", "MF", "RF", "LF"))]
            rr = h.reg_red.copy(); rr[red.index("forearm_ty")] = 1e6; R = np.diag(rr)
            jtx = h.jnames.index("forearm_tx")
            pressing = np.zeros(T, bool)
            ref = np.full(T, np.nan); onset_save = list(self._onset); self._planning = True
            for k in range(T):
                tg = [self._target(side * 5 + f, k * dt) for f in range(5)]
                pts = [(f, np.array(g[1], float), g[2]) for f, g in enumerate(tg) if g is not None and g[0] == "pt"]
                if not pts:
                    continue
                pressing[k] = any(w == cfg["w_press"] for _, _, w in pts)
                for _ in range(cfg["rail_iters"]):
                    mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
                    rows, errs = [], []
                    for f, p, w in pts:
                        J = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, J, None, h.sites[f])
                        rows.append(w * J[:, h.dadr]); errs.append(w * (p - dd.site_xpos[h.sites[f]]))
                    A = np.vstack(rows) @ h.T; e = np.concatenate(errs)
                    dq = h.T @ np.linalg.solve(A.T @ A + R, A.T @ e)
                    dd.qpos[h.qadr] = np.clip(dd.qpos[h.qadr] + 0.7 * dq, h.lo, h.hi)
                ref[k] = dd.qpos[h.qadr[jtx]]
            self._onset = onset_save; self._planning = False
            has = ~np.isnan(ref)
            x0 = float(self.ph.data.qpos[h.qadr[jtx]])
            r = ref.copy(); last = x0   # steps without targets: hold the last reference
            for k in range(T):
                if has[k]: last = r[k]
                else: r[k] = last
            lo = np.full(T, h.lo[jtx]); hi = np.full(T, h.hi[jtx])
            if cfg["rail_band"] is not None:   # slack around the IK rail while a note is pressed
                lo[pressing] = np.maximum(lo[pressing], r[pressing] - cfg["rail_band"]); hi[pressing] = np.minimum(hi[pressing], r[pressing] + cfg["rail_band"])
            # world y of the forearm body = c + s * rail
            b_id = m.jnt_bodyid[h.jid[jtx]]; ys = []
            for q in (0.0, 0.1):
                dd.qpos[:] = self.ph.data.qpos; dd.qpos[h.qadr[jtx]] = q; mujoco.mj_kinematics(m, dd); ys.append(float(dd.xpos[b_id][1]))
            hp.append(dict(r=r, has=has, lo=lo, hi=hi, x0=x0, c=ys[0], s=(ys[1] - ys[0]) / 0.1, rlo=h.lo[jtx], rhi=h.hi[jtx]))

        def solve(P, lo, hi):
            D2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(T - 2, T)) * cfg["w_smooth6"]
            W = sparse.diags(np.where(P["has"], cfg["w_track"], 1e-3))
            A = sparse.vstack([D2, W, sparse.csr_matrix(([1e2], ([0], [0])), shape=(1, T))]).tocsr()
            b = np.r_[np.zeros(T - 2), W @ P["r"], [1e2 * P["x0"]]]
            lo = lo.copy(); hi = hi.copy(); lo[0], hi[0] = min(lo[0], P["x0"]), max(hi[0], P["x0"])
            bad = lo > hi; lo[bad] = hi[bad] = 0.5 * (lo[bad] + hi[bad])
            return lsq_linear(A, b, bounds=(lo, hi + 1e-9), lsmr_tol="auto", max_iter=2000).x

        # the two forearms collide when their bodies are closer than ~0.15 m sideways: keep y_right - y_left >= gap
        R_, L_ = hp; g = cfg["hand_gap"]
        to_y = lambda P, x: P["c"] + P["s"] * x
        to_x = lambda P, y: (y - P["c"]) / P["s"]
        d = to_y(R_, R_["r"]) - to_y(L_, L_["r"]) - g      # split any deficit of the references between the hands
        fix = d < 0
        R_["r"][fix] = to_x(R_, to_y(R_, R_["r"][fix]) - d[fix] / 2); L_["r"][fix] = to_x(L_, to_y(L_, L_["r"][fix]) + d[fix] / 2)
        xr = solve(R_, R_["lo"], R_["hi"])
        for _ in range(3):   # alternate: each hand's band and the gap to the other hand's current trajectory
            ymax_l = to_y(R_, xr) - g
            lo_l, hi_l = L_["lo"].copy(), L_["hi"].copy()
            lim = to_x(L_, ymax_l)
            if L_["s"] > 0: hi_l = np.minimum(hi_l, lim)
            else: lo_l = np.maximum(lo_l, lim)
            xl = solve(L_, np.maximum(lo_l, L_["rlo"]), np.minimum(hi_l, L_["rhi"]))
            ymin_r = to_y(L_, xl) + g
            lo_r, hi_r = R_["lo"].copy(), R_["hi"].copy()
            lim = to_x(R_, ymin_r)
            if R_["s"] > 0: lo_r = np.maximum(lo_r, lim)
            else: hi_r = np.minimum(hi_r, lim)
            xr = solve(R_, np.maximum(lo_r, R_["rlo"]), np.minimum(hi_r, R_["rhi"]))
        self.plan[0], self.plan[1] = xr, xl
        self.gap_min = float((to_y(R_, xr) - to_y(L_, xl)).min())

    def act(self):
        # ik_actual: the IK starts from (a blend toward) the measured hand pose instead of its own last solution,
        # so a finger that lags is solved from where it really is
        b = self.cfg["ik_actual"]
        if b > 0:
            d = self.ph.data
            for h in self.hands:
                if h.q is not None:
                    h.q[2:] = (1 - b) * h.q[2:] + b * d.qpos[h.qadr[2:]]
        return super().act()

    def _preview(self, Ad, Bd, x, ref):
        u, pred = super()._preview(Ad, Bd, x, ref)
        side = self._side_now; b = self.cfg["bias_max"]
        if b is not None and abs(self.bias[side]) > b:   # anti-windup: a blocked rail must not wind the bias up
            u += self.bias[side] - np.clip(self.bias[side], -b, b); self.bias[side] = float(np.clip(self.bias[side], -b, b))
        return u, pred

    def _target(self, f, t):
        tg = super()._target(f, t)
        cfg = self.cfg
        if tg is None or tg[0] != "pt" or not hasattr(self, "dI") or getattr(self, "_planning", False) or (cfg["kd"] <= 0 and cfg["ktip"] <= 0):
            return tg
        # which note is this target for (sounding now, or the next one for a hover)
        segs = self.segs[f]
        cur = next(((k, a) for k, a, b in segs if a - cfg["lead"] <= t < b - cfg["lead"] - cfg["release_early"]), None)
        nid = cur or next(((k, a) for k, a, _ in segs if a - cfg["lead"] > t), None)
        if nid != self.note_id[f]:
            self.note_id[f] = nid; self.dI[f] = 0.0; self.xyI[f] = 0.0
        p = np.array(tg[1], float)
        side, g = divmod(f, 5)
        tip = self.ph.data.site_xpos[self.hands[side].sites[g]]
        if cfg["ktip"] > 0:
            self.xyI[f] = np.clip(self.xyI[f] + cfg["ktip"] * (p[:2] - tip[:2]), -cfg["ktip_max"], cfg["ktip_max"])
            p[:2] += self.xyI[f]
        if cfg["kd"] > 0 and cur is not None and tg[2] == cfg["w_press"]:
            key, t0 = cur
            on = bool(np.asarray(self.task.piano.activation, bool)[key])
            if t >= t0 and not on:
                self.dI[f] = min(cfg["kd_max"], self.dI[f] + cfg["kd"])
            p[2] -= self.dI[f]
        return (tg[0], p, tg[2])


from pin_exec import Pinned


class Pinned6(Pinned, Phrase6):
    """phrase6 with joints driven exactly along its commands (plan-quality test)"""
