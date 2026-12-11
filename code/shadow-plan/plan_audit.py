"""Plan audit under perfect execution (pin_exec, pin=all): are the planner's misses forced (fingering spans the
hand cannot make) or planner shortcomings (rail placement, hover targets pulling the hand, press depth)?
For every press target whose planned fingertip misses its key sideways, a separate IK (own MjData; planner state
untouched) re-solves the same hand:
  o_press_pin   press targets only (no hover / idle targets), rail fixed where the planner put it
  o_press_free  press targets only, rail free, started from the planned rail and from rail +-2/4/6/8 cm
For down_silent frames (fingertip at the key, key not at the bottom) it records the key depth reached, the
fingertip's x along the key vs the planned press point, and fingertip z vs the planned z.
usage (from piano-runner/code): PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/plan_audit.py <clip> ['{cfg}']
"""
import json, sys, collections as C
import numpy as np, mujoco
import seg_env as E
import attrib
from pin_exec import Pinned

SHIFTS = (0.0, 0.02, -0.02, 0.04, -0.04, 0.06, -0.06, 0.08, -0.08)


def oracle(h, start_q, targets, free_rail, iters=300):
    """same damped least squares as HandIK.solve on its own MjData; returns per-target fingertip positions"""
    m = h.m; dd = h._odd
    dd.qpos[:] = h.ph.data.qpos; dd.qpos[h.qadr] = start_q
    rr = h.reg_red_saved.copy()
    red = [n for n in h.jnames if not (n.endswith("J1") and n[:2] in ("FF", "MF", "RF", "LF"))]
    rr[red.index("forearm_ty")] = 1e6
    if not free_rail:
        rr[red.index("forearm_tx")] = 1e6
    R = np.diag(rr)
    for _ in range(iters):
        mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
        rows, errs = [], []
        for f, (val, w) in targets.items():
            J = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, J, None, h.sites[f])
            rows.append(w * J[:, h.dadr]); errs.append(w * (val - dd.site_xpos[h.sites[f]]))
        A = np.vstack(rows) @ h.T; e = np.concatenate(errs)
        dq = h.T @ np.linalg.solve(A.T @ A + R, A.T @ e)
        dd.qpos[h.qadr] = np.clip(dd.qpos[h.qadr] + 0.7 * dq, h.lo, h.hi)
    mujoco.mj_kinematics(m, dd)
    return {f: dd.site_xpos[h.sites[f]].copy() for f in targets}


class Audited(Pinned):
    def reset(self, gym_env):
        super().reset(gym_env)
        self.audit = {}; self.k_aud = 0
        for h in self.hands:
            h._odd = mujoco.MjData(h.m)

    def act(self):
        a = super().act(); k = self.k_aud; self.k_aud += 1
        wp = self.cfg["w_press"]
        for side, h in enumerate(self.hands):
            tg = getattr(h, "last_tg", None)
            if tg is None:
                continue
            press = {f: (np.array(g[1], float), 1.0) for f, g in enumerate(tg) if g is not None and g[0] == "pt" and g[2] == wp}
            miss = [f for f, (p, _) in press.items() if abs(h.ik_xy[f][1] - p[1]) > 0.008]
            if not miss:
                continue
            rec = dict(n_press=len(press), span=(max(p[1] for p, _ in press.values()) - min(p[1] for p, _ in press.values())) * 1000)
            o1 = oracle(h, h.q, press, free_rail=False)
            rec["o_press_pin"] = max(abs(o1[f][1] - press[f][0][1]) for f in press) * 1000
            best = 1e9
            jtx = h.jnames.index("forearm_tx")
            for s in SHIFTS:
                q0 = h.q.copy(); q0[jtx] = np.clip(q0[jtx] + s, h.lo[jtx], h.hi[jtx])
                o2 = oracle(h, q0, press, free_rail=True)
                best = min(best, max(abs(o2[f][1] - press[f][0][1]) for f in press) * 1000)
                if best < 5:
                    break
            rec["o_press_free"] = best
            for f in miss:
                self.audit[(k, side * 5 + f)] = rec
        return a


if __name__ == "__main__":
    clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
    cfg = dict(dict(pin="all", press_extra=0.005), **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}))
    for c in sys.argv[1].split(","):
        ctl = Audited(**cfg); ctl.frame_log = []
        r = attrib.run(clips[int(c)], ctl)
        print(json.dumps(dict(clip=int(c), f1=r["f1"], fn_causes=r["fn_causes"], fp_causes=r["fp_causes"], frames=ctl.frame_log)), flush=True)
