"""Plan vs execution: phrase3 with chosen joints driven exactly along the planner's own joint commands.

Each control step phrase3 produces a full joint vector per hand (rail plan + IK, h.q). The real run hands that to
the position servos. Here, before every physics substep, the chosen joints are set to the command (linear in time
from the previous command over the control step, velocity = difference / dt), so those joints follow the plan
perfectly while keys, contacts and the unpinned joints are simulated as usual.
  pin = "all"   every arm/wrist/finger joint: what the plan alone would play
        "rail"  forearm slides only: removes rail lag
        "hand"  wrist + fingers only: removes finger/wrist servo error
        "none"  the real run
Used through attrib.py: --ctl=pin_exec:Pinned '{"pin": "all", ...phrase3 cfg}'
"""
import numpy as np, mujoco
from phrase3 import Phrase3


class Pinned(Phrase3):
    def reset(self, gym_env):
        super().reset(gym_env)
        ph = self.ph; m = ph.model.ptr; d = ph.data.ptr
        mode = self.cfg.get("pin", "all")
        self.n_sub = max(1, int(round(self.dt / m.opt.timestep)))
        self.pin_idx = []
        for h in self.hands:
            sel = [i for i, n in enumerate(h.jnames)
                   if mode == "all" or (mode == "rail" and n.startswith("forearm")) or (mode == "hand" and not n.startswith("forearm"))]
            self.pin_idx.append(np.array(sel, int))
        self.cmd = None; self.sub_i = 0
        if self.cfg.get("rail_free"):   # plan test: the IK also picks the rail every step (no lag when pinned)
            for h in self.hands:
                red = [n for n in h.jnames if not (n.endswith("J1") and n[:2] in ("FF", "MF", "RF", "LF"))]
                ix = red.index("forearm_tx")
                if getattr(h, "_solve_rf", None) is None:
                    h._solve_rf = h.solve

                    def solve(targets, iters=None, h=h, ix=ix):
                        rr = h.reg_red.copy(); h.reg_red = h.reg_red.copy(); h.reg_red[ix] = self.cfg["reg_arm"]
                        try:
                            return h._solve_rf(targets, iters)
                        finally:
                            h.reg_red = rr
                    h.solve = solve
        if mode == "none" or getattr(ph, "_pin_wrapped", False):
            ph._pin_owner = self
            return
        orig = ph.step

        def step(nstep=1, ph=ph):
            ctl = ph._pin_owner
            for _ in range(nstep):
                if ctl.cmd is not None:
                    a = min(1.0, (ctl.sub_i + 1) / ctl.n_sub)
                    for h, sel, (q0, q1) in zip(ctl.hands, ctl.pin_idx, ctl.cmd):
                        if len(sel) == 0:
                            continue
                        d.qpos[h.qadr[sel]] = q0[sel] + a * (q1[sel] - q0[sel])
                        d.qvel[h.dadr[sel]] = (q1[sel] - q0[sel]) / ctl.dt
                    mujoco.mj_forward(m, d)
                    ctl.sub_i += 1
                orig(1)
        ph.step = step; ph._pin_wrapped = True; ph._pin_owner = self

    def act(self):
        d = self.ph.data
        q_now = [d.qpos[h.qadr].copy() for h in self.hands]
        a = super().act()
        self.cmd = [(q0, h.q.copy()) for h, q0 in zip(self.hands, q_now)]
        self.sub_i = 0
        return a
