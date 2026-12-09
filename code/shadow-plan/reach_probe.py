"""Real sideways reach of each Shadow finger with the forearm rail held still: the finger presses a point dy off its
calibrated pressing offset (other fingers idle above the keys); reach = largest |dy| with IK tip error < 4 mm.
usage: PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/reach_probe.py"""
import json, numpy as np, seg_env as E
import phrase as Pm
from ik_nominal import IDLE_Z
clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
env = E.make_seg_env([clips[470]], seed=0, weights={"wrong_penalty": 0, "prepos": 0, "smooth": 0, "idle_lift": 0}, finger_ahead=True)
env.reset(); ctl = Pm.PhrasePlanner(); ctl.reset(env); ph = ctl.ph
for side, h in enumerate(ctl.hands):
    jtx = h.jnames.index("forearm_tx"); off = ctl._calibrate(h, jtx)
    rr0 = h.reg_red.copy(); red = [n for n in h.jnames if not (n.endswith("J1") and n[:2] in ("FF", "MF", "RF", "LF"))]
    rr = rr0.copy(); rr[red.index("forearm_tx")] = 1e6; rr[red.index("forearm_ty")] = 1e6; h.reg_red = rr
    rail = float(ph.data.qpos[h.qadr[jtx]])
    ki = next(iter(k for k in ctl.keyinfo.values() if not k["black"]))
    z = ki["top"] - ki["travel"] - ctl.cfg["press_extra"] + 0.008; x = ki["xy"][0]
    out = []
    for f in range(5):
        ok = []
        for dy in np.arange(-0.05, 0.0501, 0.005):
            h.q = ph.data.qpos[h.qadr].copy(); h.q[jtx] = rail; h.q_prev = None
            p = np.array([x, rail + off[f] + dy, z])
            tg = [("pt", p, 1.0) if g == f else ("zmin", IDLE_Z, 0.5) for g in range(5)]
            h.solve(tg, iters=200)
            if np.linalg.norm(h.ik_xy[f] - p) < 0.004:
                ok.append(dy)
        out.append((round(min(ok) * 1000) if ok else None, round(max(ok) * 1000) if ok else None))
    h.reg_red = rr0
    print("RL"[side], "reach per finger th..lf (mm, min..max dy around pressing offset):", out)
