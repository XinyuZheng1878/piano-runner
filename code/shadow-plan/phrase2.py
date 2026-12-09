"""phrase2: phrase.py + our own fingering for the Shadow hands (fingering does not count in F1; only the keys do).

phrase.py follows the PIG (human) fingering. On the Shadow hand that often asks one hand to cover keys no single
forearm-rail position can reach (each finger reaches +-reach around its pressing offset), so the rail plan breaks a
note's window ("plan_off": 29% of the missed key-frames on the 42 clips). Here, at reset, per hand (the PIG hand split
is kept), phrase_dp.plan() re-chooses every note's finger together with the hand windows for the whole clip:
fewest rail moves, lateness under the rail's measured move time, the fingers' real pressing offsets (calibrated)
and reach. The new per-finger note lists replace the PIG ones; everything after (rail plan, preview control, IK,
press timing) is phrase.py unchanged.
cfg (besides phrase.py's): dp_reach, dp_reach_th (m), dp_w_late, dp_w_shift, dp_w_dist, dp_dwell (steps)
"""
import numpy as np
from ik_nominal import IKNominal
from phrase import PhrasePlanner, DEFAULT as PH_DEFAULT
import phrase_dp as PD

DEFAULT = dict(PH_DEFAULT, dp_reach=0.012, dp_reach_th=0.010, dp_w_late=0.5, dp_w_shift=1.0, dp_w_dist=0.2, dp_dwell=1, sync_reach=True)


def rail_steps(d):
    """control steps (50 ms) for the forearm rail to move d metres and settle within 3 mm (exact rail model +
    phrase.py's preview controller: 12-50 mm 4, 100-200 mm 6, 400 mm 11)"""
    return 4 + int(round(d / 0.057))


class _Refinger(IKNominal):
    def reset(self, gym_env):
        super().reset(gym_env)
        cfg, dt = self.cfg, self.dt
        self.dp_info = {}
        new = {g: [] for g in range(10)}
        for side, h in enumerate(self.hands):
            jtx = h.jnames.index("forearm_tx")
            off = self._calibrate(h, jtx)
            notes = [(int(round(t0 / dt)), max(int(round(t1 / dt)), int(round(t0 / dt)) + 1), key)
                     for f in range(5) for key, t0, t1 in self.segs[side * 5 + f]]
            if not notes:
                continue
            key_y = np.array([self.keyinfo[k]["xy"][1] for k in range(88)])
            res = PD.plan(notes, key_y, {f: float(off[f]) for f in range(5)},
                          {f: cfg["dp_reach_th"] if f == 0 else cfg["dp_reach"] for f in range(5)}, rail_steps,
                          dwell=cfg["dp_dwell"], w_late=cfg["dp_w_late"], w_shift=cfg["dp_w_shift"], w_dist=cfg["dp_w_dist"],
                          keep="high" if side == 0 else "low")
            for n in res["notes"]:
                if n["finger"] >= 0:
                    new[side * 5 + n["finger"]].append((n["key"], n["t0"] * dt, n["t1"] * dt))
            self.dp_info[side] = dict(windows=len(res["windows"]), dropped=sum(n["finger"] < 0 for n in res["notes"]),
                                      late=sum(w["late"] for w in res["windows"]))
        self.segs = {g: sorted(v, key=lambda x: x[1]) for g, v in new.items()}


class PhraseDP(PhrasePlanner, _Refinger):
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)
        # the rail plan must use the same reach the fingering assumed
        if self.cfg["sync_reach"]:
            self.cfg["reach"], self.cfg["reach_th"] = self.cfg["dp_reach"], self.cfg["dp_reach_th"]
