"""Does a small perturbation carry over? Play a clip with the phrase planner; at step T_P add delta to the normalised
action (all channels / rail only / fingers only) for N steps; compare fingertips with the unperturbed run step by
step (mean |tip - tip_ref| over the 10 fingertips, mm) and the F1 of the rest of the clip.
usage: PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/offset_test.py 470 [--ctl=phrase:PhrasePlanner]"""
import json, sys, importlib, numpy as np, seg_env as E
clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
mod, cls = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--ctl=")), "phrase:PhrasePlanner").split(":")
Ctl = getattr(importlib.import_module(mod), cls)
CFG = json.loads(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cfg=")), "{}"))


def play(clip, pert=None):
    env = E.make_seg_env([clip], seed=0, weights={"wrong_penalty": 0, "prepos": 0, "smooth": 0, "idle_lift": 0}, finger_ahead=True)
    env.reset(); ctl = Ctl(**CFG); ctl.reset(env); task = E.inner_task(env); ph = ctl.ph
    sites = [s for h in ctl.hands for s in h.sites]; tips, on_l, want_l = [], [], []
    i = 0; done = False
    while not done:
        want = task._goal_state[0][:-1] > 0.5
        a = ctl.act().copy()
        if pert and pert[0] <= i < pert[0] + pert[1]:
            a[pert[2]] = np.clip(a[pert[2]] + pert[3], -1, 1)
        _, _, te, tr, _ = env.step(a); done = te or tr; i += 1
        tips.append(np.array([ph.data.site_xpos[s].copy() for s in sites]))
        on_l.append(np.asarray(task.piano.activation, bool).copy()); want_l.append(want)
    return np.array(tips), np.array(on_l), np.array(want_l), ctl


def f1(on, want):
    tp = (on & want).sum(); return 2 * tp / max(2 * tp + (on & ~want).sum() + (~on & want).sum(), 1)


for c in [a for a in sys.argv[1:] if not a.startswith("--")][0].split(","):
    clip = clips[int(c)]
    tref, onr, wr, ctl = play(clip)
    rail = [i for h in ctl.hands for i in h.ftx if h.act[i][0] == 0]
    fingers = [i for h in ctl.hands for i, ix in h.act.items() if not h.jnames[ix[0]].startswith(("forearm", "WR"))]
    T = len(tref); tp_ = T // 3
    print(f"clip {c}: F1 unperturbed {f1(onr, wr):.3f}, after step {tp_}: {f1(onr[tp_:], wr[tp_:]):.3f}")
    import os
    tests = [(1, 0.1), (10, 0.1), (1, 0.3), (10000, 0.02), (10000, 0.05)] if not os.environ.get("CONST_ONLY") else [(10000, 0.02), (10000, 0.05)]
    for name, idx in (("all", slice(0, 44)), ("rail", rail), ("fingers", fingers)):
        for n, dlt in tests:
            tp2, on2, w2, _ = play(clip, (tp_, n, idx, dlt))
            dev = np.abs(tp2 - tref).max(2).mean(1) * 1000
            seg = lambda a, b: dev[tp_ + a:tp_ + b].mean() if tp_ + a < T else float("nan")
            print(f"  {name:7s} delta {dlt} x {'rest' if n > 999 else n:>4} steps: tip deviation mm  0-5 {seg(0, 5):5.1f} | 5-20 {seg(5, 20):5.1f} | 20-60 {seg(20, 60):5.1f} | 60+ {seg(60, T):5.1f}   F1 after {f1(on2[tp_:], w2[tp_:]):.3f}")
