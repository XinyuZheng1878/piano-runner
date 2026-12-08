"""Arm-stiffness sweep: score the original plan and plan5 'fixed' targets with the arm servo kp scaled by s
(kv scaled by sqrt(s), so the damping ratio stays 1). Also logs per-step arm error for the carry-over check.
usage: "$PY" diag/stiff.py --clip 470 --out diag/out_stiff"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import rm75_env as E
import plan as P

ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--out", default="diag/out_stiff")
ap.add_argument("--scales", default="1,3,10,30")
a = ap.parse_args()
root = Path(__file__).resolve().parent
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0)
hands = (g.task.right_hand, g.task.left_hand)
ph = g._env.physics
base = [(ph.bind(h.actuators[:7]).gainprm[:, 0].copy(), ph.bind(h.actuators[:7]).biasprm[:, 2].copy()) for h in hands]


def set_scale(physics, s):
    for h, (kp, kv) in zip(hands, base):
        b = physics.bind(h.actuators[:7])
        b.gainprm[:, 0] = kp * s; b.biasprm[:, 1] = -kp * s; b.biasprm[:, 2] = kv * np.sqrt(s)


def play(tgt, s, log=False):
    """returns f1, physics_error, and (if log) per-step arrays: arm |ctrl-qpos| max (rad), keys pressed, cmd change"""
    orig = g.task.before_substep

    def hook(physics, action, rs):
        set_scale(physics, s); orig(physics, action, rs)
    g.task.before_substep = hook
    tp = fp = fn = 0; err = []; on_any = []; perr = False
    try:
        g.reset()
        while True:
            t = min(g.task._t_idx, len(tgt) - 1)
            want = g.task._goal_state[0][:-1] > 0.5
            _, _, te, tr, inf = g.step(P.to_action(g, tgt[t]))
            on = np.asarray(g.task.piano.activation, bool)
            tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
            if log:
                p = g._env.physics
                e = np.r_[[np.abs(p.bind(h.actuators[:7]).ctrl - p.bind(h.joints[:7]).qpos) for h in hands]]
                err.append(e.max(1)); on_any.append(int(on.sum()))
            if inf.get("physics_error"):
                perr = True
            if te or tr:
                break
    finally:
        g.task.before_substep = orig
        set_scale(g._env.physics, 1.0)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = round(2 * pr * rc / max(pr + rc, 1e-9), 4)
    return f1, perr, (np.array(err), np.array(on_any)) if log else None


pl = P.Planner(g)
plans = {"plan": P.build(pl)[0], "fixed": np.load(root / "out_p5" / f"t{a.clip}_fixed.npz")["targets"]}
res = dict(clip=a.clip, notes_per_s=c.get("notes_per_s"))
out = Path(a.out); out.mkdir(exist_ok=True)
for name, tgt in plans.items():
    for s in [float(x) for x in a.scales.split(",")]:
        log = name == "fixed" and s in (1.0, 10.0)
        f1, perr, lg = play(tgt, s, log)
        res[f"{name}_x{s:g}"] = dict(f1=f1, physics_error=perr)
        if log:
            np.savez(out / f"log{a.clip}_{name}_x{s:g}.npz", err=lg[0], on=lg[1], cmd=tgt[:, np.r_[0:7, 23:30]])
print(json.dumps(res), flush=True)
(out / f"s_{a.clip}.json").write_text(json.dumps(res))
