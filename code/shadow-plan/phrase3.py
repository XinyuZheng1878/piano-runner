"""phrase3: phrase.py + closed loop against constant offsets + converged IK (Shadow hands, OmniPiano sim).

Offset test (offset_test.py): with phrase.py a one-step kick decays within ~1 s, but a constant bias on the
action (what a residual policy adds) leaves a steady 2-7 mm fingertip offset, because nothing closes the loop on
position. (The old ik_nominal is worse: its IK warm-starts from its own previous solution and feeds that
solution's velocity to the rail, so even a single kick is absorbed into the redundant joints and persists.)
  rail_obs  the rail preview controller also estimates a constant input bias b from (measured - predicted)
            position each step (b += rail_obs_gain * err / B) and subtracts it from its command
  ki        ik_nominal's integral fingertip xy correction (per target, reset on key change)
  ik_iters  80 (25 leaves some steps unconverged; +0.01 F1)
  timing    look 0 / lead 0.05 / release_early -0.05: targets for *now* (phrase.py aimed one step ahead), the
            press still starts 50 ms before the onset, the release is on time; fingers no longer hover over the
            next note early (+0.02)
  jint      integral on joint error, lateral joints only (J4 spread, THJ5, WRJ2): +0.008 (noisy: 0.471-0.486 over
            gains 0.3-1.0); on flexion joints it presses neighbours (more wrong notes)
  tried, worse or no gain (off): trunc (release a held note when the next one is out of span), finger_lead
            (velocity feed-forward on finger joints), hover_gate, prio (sounding note first when one hand spans far: 0.456-0.463), DP refingering
            (phrase2.py)
  hover_gate (off by default; tried: worse) a hover target out of reach of the planned rail becomes idle
"""
import numpy as np
from phrase import PhrasePlanner, DEFAULT as PH_DEFAULT
from ik_nominal import IDLE_Z, IKNominal

DEFAULT = dict(PH_DEFAULT, look=0, lead=0.05, release_early=-0.05, hover_gate=False, hover_reach=0.03, ik_iters=80, rail_obs=True, rail_obs_gain=0.3, ki=0.0,
               trunc=False, trunc_reach=0.03, trunc_gap=0.05,
               finger_lead=0.0, jint=0.6, jint_max=0.1, jint_lateral=True,
               prio=False, prio_near=0.06, prio_age=0.1, w_held=0.2, w_far=0.1)


class _Truncate(IKNominal):
    """trunc: a held note is released when a later note of the same hand starts whose rail position cannot
    coexist with it (finger centres c = key_y - offset, |c_A - c_B| > 2 * trunc_reach): the IK would otherwise
    compromise between the two and usually miss both."""
    def reset(self, gym_env):
        super().reset(gym_env)
        cfg = self.cfg; self.trunc_info = 0
        if not cfg["trunc"]:
            return
        for side, h in enumerate(self.hands):
            off = PhrasePlanner._calibrate(self, h, h.jnames.index("forearm_tx"))
            notes = [(g, i, key, t0, t1) for g in range(side * 5, side * 5 + 5) for i, (key, t0, t1) in enumerate(self.segs[g])]
            ends = {(g, i): t1 for g, i, _, _, t1 in notes}
            for gA, iA, kA, a0, a1 in notes:
                cA = self.keyinfo[kA]["xy"][1] - off[gA - side * 5]
                for gB, iB, kB, b0, b1 in notes:
                    if gB == gA or not (a0 < b0 < ends[(gA, iA)]):
                        continue
                    cB = self.keyinfo[kB]["xy"][1] - off[gB - side * 5]
                    if abs(cA - cB) > 2 * cfg["trunc_reach"]:
                        ends[(gA, iA)] = max(a0 + self.dt, b0 - cfg["trunc_gap"]); self.trunc_info += 1
            for g in range(side * 5, side * 5 + 5):
                self.segs[g] = [(key, t0, ends[(g, i)]) for i, (key, t0, t1) in enumerate(self.segs[g])]


class Phrase3(PhrasePlanner, _Truncate):
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)

    def _calibrate(self, h, jtx):
        off = super()._calibrate(h, jtx); self.offs.append(off); return off

    def reset(self, gym_env):
        self.offs = []
        super().reset(gym_env)
        self.bias = [0.0, 0.0]; self.pred_x = [None, None]
        self._onset = [None] * 10
        # sounding-note priority: when targets of one hand are far apart, the newest press keeps full weight;
        # older (held) presses and hovers far from it are down-weighted so the IK stops compromising
        for side, h in enumerate(self.hands):
            if getattr(h, "_solve_p3", None) is None:
                h._solve_p3 = h.solve

            def solve(targets, iters=None, h=h, side=side):
                c = self.cfg
                if c["prio"] and targets is not None and len(targets) == 5:
                    on = [self._onset[side * 5 + g] for g in range(5)]
                    if any(o is not None for o in on):
                        g_new = max((g for g in range(5) if on[g] is not None), key=lambda g: on[g])
                        y_new = targets[g_new][1][1]
                        targets = list(targets)
                        for g, tg in enumerate(targets):
                            if g == g_new or tg is None or tg[0] != "pt" or abs(tg[1][1] - y_new) <= c["prio_near"]:
                                continue
                            if on[g] is not None:
                                if on[g] < on[g_new] - c["prio_age"]:
                                    targets[g] = (tg[0], tg[1], c["w_held"])
                            else:
                                targets[g] = (tg[0], tg[1], c["w_far"])
                return h._solve_p3(targets, iters)
            h.solve = solve
        # finger/wrist joints: velocity lead (servo lag) and an integral on joint error (constant offsets)
        cfg = self.cfg; d = self.ph.data
        for h in self.hands:
            h.jI = {}; h.last_cmd = {}
            if getattr(h, "_ctrl0", None) is None:
                h._ctrl0 = h.ctrl

            def ctrl(q, q_prev, dt, h=h):
                out = h._ctrl0(q, q_prev, dt)
                for i, ix in h.act.items():
                    if i in h.ftx:
                        continue
                    if cfg["finger_lead"] > 0 and q_prev is not None:
                        out[i] += cfg["finger_lead"] * sum(q[j] - q_prev[j] for j in ix) / dt
                    if cfg["jint"] > 0 and (not cfg["jint_lateral"] or h.jnames[ix[0]].endswith(("J4", "THJ5", "WRJ2"))):
                        meas = sum(d.qpos[h.qadr[j]] for j in ix)
                        if i in h.last_cmd:
                            h.jI[i] = float(np.clip(h.jI.get(i, 0.0) + cfg["jint"] * (h.last_cmd[i] - meas), -cfg["jint_max"], cfg["jint_max"]))
                        h.last_cmd[i] = out[i]
                        out[i] += h.jI.get(i, 0.0)
                return out
            h.ctrl = ctrl

    def _target(self, f, t):
        tg = super()._target(f, t)
        cfg = self.cfg
        t0 = next((a for _, a, b in self.segs[f] if a - cfg["lead"] <= t < b - cfg["lead"] - cfg["release_early"]), None)
        self._onset[f] = t0 if (tg is not None and tg[0] == "pt" and tg[2] == cfg["w_press"]) else None
        if not cfg["hover_gate"] or tg is None or tg[0] != "pt" or tg[2] != cfg["w_hover"] or not hasattr(self, "plan"):
            return tg
        side, g = divmod(f, 5)
        k = int(np.clip(round(t / self.dt), 0, len(self.plan[side]) - 1))
        if abs(tg[1][1] - (self.plan[side][k] + self.offs[side][g])) > cfg["hover_reach"]:
            return ("zmin", IDLE_Z, cfg["w_idle"])
        return tg

    def _preview(self, Ad, Bd, x, ref):
        side = self._side_now
        if self.cfg["rail_obs"] and self.pred_x[side] is not None:
            err = x[0] - self.pred_x[side][0]
            self.bias[side] += self.cfg["rail_obs_gain"] * err / max(Bd[0], 1e-9)
        u, pred = super()._preview(Ad, Bd, x, ref)
        b = self.bias[side] if self.cfg["rail_obs"] else 0.0
        self.pred_x[side] = Ad @ x + Bd * (u)   # what happens if the applied input is u + bias, with the bias cancelled
        return u - b, pred

    def act(self):
        # phrase.act calls _preview once per hand in hand order; tell it which hand
        self._k_side = 0
        orig = self._preview

        def wrapped(Ad, Bd, x, ref):
            self._side_now = self._k_side; self._k_side += 1
            return orig(Ad, Bd, x, ref)
        self._preview = wrapped
        try:
            return super().act()
        finally:
            del self._preview
