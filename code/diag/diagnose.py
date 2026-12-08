"""Where does "score + fingering plan -> joint commands" lose notes? (RM75 + L20 sim, rm75-plan/plan.py)

For one clip it plays the plan under four conditions and labels every planned note and every wrong key-frame:

  geom   : static check of the plan itself (IK pose with the pressing finger curled): is the planned fingertip over its key?
  kin    : perfect tracking - every physics substep the joints are set to the commanded pose (no dynamics, no speed limits)
  nolim  : real dynamics, no per-step speed limits on the commands
  real   : the training/real-robot setting (speed limits on, dynamics on)

Per note (side, finger, key, onset t0, end t1) in each run:
  hit / onset delay (steps) / coverage of [t0, t1), lateral error of the planned fingertip at onset (vs key half-width),
  lowest height of that fingertip during the note (vs key top).
Miss causes (first that applies): plan_drop (planner gave the note no own finger), plan_geom (planned pose misses the key),
  not_arrived (fingertip not over the key at onset+1), no_press (over the key, but the key never sounded), else hit.
Wrong key-frames (fp) are blamed on: late_release (the key was wanted in the previous frames), else the fingertip closest above
  that key: planned finger of a current note (neighbour hit) / idle finger / other hand.

usage: source diag/env.sh; $PY diag/diagnose.py --clip 470 [--out diag/out]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

import rm75_env as E
import plan as P

FINGERS = P.FINGERS
PRESS_DEPTH = float(os.environ.get("DIAG_PRESS_DEPTH", 0.01))


def note_list(pl, info):
    out = []
    for side in ("right", "left"):
        for n in info[side]:
            out.append(dict(side=side, finger=int(n["finger"]), key=int(n["key"]), t0=int(n["t0"]), t1=int(n["t1"]),
                            anchor=float(n["anchor"])))
    # notes the planner gave the same finger as another note of the same onset (chord too wide): mark as dropped
    seen = {}
    for n in out:
        k = (n["side"], n["t0"], n["finger"])
        n["dropped"] = k in seen
        seen[k] = 1
    return sorted(out, key=lambda n: (n["t0"], n["key"]))


def geom_check(pl, tgt, notes):
    """Static: arm at its planned pose for the note (mid-press step), hand channels as commanded; tip vs key centre."""
    for n in notes:
        ao, ho = P.SIDE[n["side"]]
        t = min(n["t0"] + 1, len(tgt) - 1)
        tips = pl.tips(n["side"], np.r_[tgt[t, ao:ao + 7], tgt[t, ho:ho + 16]])
        tip = tips[n["finger"]]
        n["geom_dy"] = float(tip[1] - pl.key_y[n["key"]])
        n["geom_dz"] = float(tip[2] - pl.key_top[n["key"]])
        n["geom_dx_front"] = float(tip[0] - pl.key_front[n["key"]])  # > 0: the curled tip is past the key's front edge


def run(g, pl, tgt, mode):
    """Plays tgt; per-step logs. mode: real (speed limits) | nolim (no per-step speed limits)."""
    task = g.task
    saved = (g.ARM_STEP, g.HAND_STEP)
    if mode == "nolim":
        g.ARM_STEP, g.HAND_STEP = 1e9, 1e9
    orig_hook = task.before_substep
    hands = (task.right_hand, task.left_hand)
    base = [(g._env.physics.bind(h.actuators[:7]).gainprm[:, 0].copy(), g._env.physics.bind(h.actuators[:7]).biasprm[:, 2].copy()) for h in hands]

    def hook(physics, action, rs):  # --kp-scale: stiffer arm servo (damping ratio kept); mode ideal: arm clamped to its targets
        for h, (kp, kv) in zip(hands, base):
            b = physics.bind(h.actuators[:7])
            b.gainprm[:, 0] = kp * KP_SCALE; b.biasprm[:, 1] = -kp * KP_SCALE; b.biasprm[:, 2] = kv * np.sqrt(KP_SCALE)
        orig_hook(physics, action, rs)
        if mode == "ideal":
            for h in hands:
                physics.bind(h.joints[:7]).qpos = physics.bind(h.actuators[:7]).ctrl
                physics.bind(h.joints[:7]).qvel = 0
    task.before_substep = hook
    g.reset()
    L = dict(on=[], want=[], tips=[], cmd=[], depth=[])
    try:
        while True:
            t = min(task._t_idx, len(tgt) - 1)
            want = task._goal_state[0][:-1] > 0.5
            _, _, te, tr, info = g.step(P.to_action(g, tgt[t]))
            if info.get("physics_error"):
                L["physics_error"] = True
                break
            ph = g._env.physics
            on = np.asarray(task.piano.activation, bool)
            tips = np.array([[ph.named.data.site_xpos[f"{s}_rm75_l20/{s}_{f}_tip"] for f in FINGERS] for s in ("right", "left")])
            L["on"].append(on.copy()); L["want"].append(want.copy()); L["tips"].append(tips)
            L["cmd"].append(g.prev.copy()); L["depth"].append(np.asarray(task.piano._normalized_state).copy())
            if te or tr:
                break
    finally:
        g.ARM_STEP, g.HAND_STEP = saved
        task.before_substep = orig_hook
        for h, (kp, kv) in zip(hands, base):  # restore the stock arm gains
            b = g._env.physics.bind(h.actuators[:7]); b.gainprm[:, 0] = kp; b.biasprm[:, 1] = -kp; b.biasprm[:, 2] = kv
    out = {k: np.array(v) if isinstance(v, list) else v for k, v in L.items()}
    # index logs like task._notes: reset already used the first frames (settle), pad them
    off = task._t_idx - len(L["on"]) if not L.get("physics_error") else 0
    for k in ("on", "want", "tips", "cmd", "depth"):
        pad = np.repeat(out[k][:1], off, axis=0)
        if k in ("on", "want"):
            pad[:] = False
        elif k == "depth":
            pad[:] = 0
        out[k] = np.concatenate([pad, out[k]])
    return out


def fk_tip(pl, side, vec47, finger):
    ao, ho = P.SIDE[side]
    return pl.tips(side, np.r_[vec47[ao:ao + 7], vec47[ho:ho + 16]])[finger]


a_planner = "plan"
KP_SCALE = 1.0


def analyse(pl, tgt, notes, L, mode):
    on, want, tips, cmd, depth = L["on"], L["want"], L["tips"], L["cmd"], L["depth"]
    T = len(on)
    hw = pl.half_w
    res = []
    for n in notes:
        k, s, f = n["key"], 0 if n["side"] == "right" else 1, n["finger"]
        if n["t0"] >= T:
            continue
        t0, t1 = n["t0"], min(max(n["t1"], n["t0"] + 1), T)
        win = on[t0:t1, k]
        hit = bool(win.any())
        delay = int(np.argmax(win)) if hit else None
        ta = min(t0 + 1, T - 1)
        dy_plan = float(fk_tip(pl, n["side"], tgt[min(ta, len(tgt) - 1)], f)[1] - pl.key_y[k])
        dy_cmd = float(fk_tip(pl, n["side"], cmd[ta], f)[1] - pl.key_y[k])
        dys = tips[t0:t1, s, f, 1] - pl.key_y[k]
        dy_act = float(dys[min(1, len(dys) - 1)])
        dy_best = float(dys[np.argmin(np.abs(dys))])
        zmin = float(tips[t0:t1, s, f, 2].min() - pl.key_top[k])
        dmax = float(depth[t0:t1, k].max())
        if hit:
            cause = "late" if delay >= 2 else "hit"
        elif n["dropped"]:
            cause = "plan_drop"
        elif abs(n["geom_dy"]) > hw[k]:
            cause = "plan_geom"
        elif abs(dy_cmd) > hw[k]:
            cause = "speed_limit"
        elif abs(dy_best) > hw[k]:
            cause = "tracking"
        elif dmax > 0.3:
            cause = "partial_press"
        else:
            cause = "no_press"
        si = 0 if n["side"] == "right" else 1
        slid = float((tips[t0:t1, si, f, 0] > pl.key_front[k]).mean())
        res.append(dict(n, mode=mode, slid_front_frac=slid, geom_bad=bool(abs(n["geom_dy"]) > hw[k]), hit=hit, delay=delay, cov=float(win.mean()), dy_plan=dy_plan, dy_cmd=dy_cmd,
                        dy_act=dy_act, dy_best=dy_best, zmin=zmin, depth_max=dmax, half_w=float(hw[k]), cause=cause))
    # wrong key-frames
    fpc = dict(late_release=0, neighbour=0, idle_finger=0, other_hand=0)
    cur_fingers = {}
    for n in notes:
        for t in range(n["t0"], min(n["t1"], T)):
            cur_fingers.setdefault(t, set()).add((0 if n["side"] == "right" else 1, n["finger"]))
    for t in range(T):
        for k in np.where(on[t] & ~want[t])[0]:
            if t > 0 and want[max(0, t - 2):t, k].any():
                fpc["late_release"] += 1; continue
            d = np.abs(tips[t, :, :, 1] - pl.key_y[k]) + 10 * np.maximum(0, tips[t, :, :, 2] - pl.key_top[k] - 0.01)
            s, f = np.unravel_index(np.argmin(d), d.shape)
            if (s, f) in cur_fingers.get(t, set()):
                fpc["neighbour"] += 1
            elif any(ss == s for ss, _ in cur_fingers.get(t, set())):
                fpc["idle_finger"] += 1
            else:
                fpc["other_hand"] += 1
    tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    fnc = dict(never=0, late_onset=0, gap_slid_off_front=0, gap_slid_sideways=0, gap_plan_lifted=0, gap_arm_moving=0, gap_other=0)
    byk = {}
    for r_ in res:
        byk.setdefault(r_["key"], []).append(r_)
    for t in range(T):
        for k in np.where(~on[t] & want[t])[0]:
            rr = [x for x in byk.get(k, []) if x["t0"] <= t < max(x["t1"], x["t0"] + 1)]
            if not rr or not rr[0]["hit"]:
                fnc["never"] += 1
            elif t < rr[0]["t0"] + (rr[0]["delay"] or 0):
                fnc["late_onset"] += 1
            else:
                x = rr[0]; ao, ho = P.SIDE[x["side"]]; tt = min(t, len(tgt) - 1)
                si = 0 if x["side"] == "right" else 1
                if tips[t, si, x["finger"], 0] > pl.key_front[k]:
                    fnc["gap_slid_off_front"] += 1
                elif abs(tips[t, si, x["finger"], 1] - pl.key_y[k]) > hw[k]:
                    fnc["gap_slid_sideways"] += 1
                elif a_planner == "plan" and tgt[tt, ho + P.KNUCKLE[x["finger"]]] != P.PRESS:
                    fnc["gap_plan_lifted"] += 1
                elif np.abs(tgt[tt, ao:ao + 7] - tgt[min(x["t0"] + 1, len(tgt) - 1), ao:ao + 7]).max() > 0.02:
                    fnc["gap_arm_moving"] += 1
                else:
                    fnc["gap_other"] += 1
    return res, dict(mode=mode, f1=round(f1, 4), tp=tp, fp=fp, fn=fn, fp_causes=fpc, fn_causes=fnc,
                     physics_error=bool(L.get("physics_error")))


def features(notes):
    """Musical context per note: hand jump since the previous onset of the same hand, time since it, chord size, black,
    same-finger repeat, new hand position."""
    by = {}
    for n in notes:
        by.setdefault(n["side"], []).append(n)
    for side, ns in by.items():
        onsets = sorted({n["t0"] for n in ns})
        prev = {}
        for i, t0 in enumerate(onsets):
            grp = [n for n in ns if n["t0"] == t0]
            pg = [n for n in ns if i and n["t0"] == onsets[i - 1]]
            for n in grp:
                n["chord"] = len(grp)
                n["ioi"] = t0 - onsets[i - 1] if i else 99
                n["jump"] = abs(n["anchor"] - pg[0]["anchor"]) if pg else 0.0
                n["rep_finger"] = bool(prev.get(n["finger"]) is not None and t0 - prev[n["finger"]] <= 3)
            for n in grp:
                prev[n["finger"]] = t0
    return notes


def patch_ik(w, iters, press=False):
    """Same IK as plan.Planner.ik, but with a chosen pull-to-home weight and iteration count."""
    def ik(self, side, targets, iters_=None, idle_z=None):
        key = (side, idle_z, tuple(sorted((f, tuple(np.round(t, 4))) for f, t in targets.items())))
        if key in self._ik_cache:
            return self._ik_cache[key]
        ao, ho = P.SIDE[side]
        a = np.r_[self.home[ao:ao + 7], self.home[ho:ho + 16]]
        lo, hi = self.g.lo[ao:ao + 7], self.g.hi[ao:ao + 7]
        fs = sorted(targets)
        if press:  # solve for the moment of the press: pressing fingers curled, tips at the key surface
            targets = {f: t - np.array([0, 0, P.HOVER + PRESS_DEPTH]) for f, t in targets.items()}
            for f in fs:
                a[7 + P.KNUCKLE[f]] = P.PRESS
        idle = [f for f in P.PLAY if f not in targets] if idle_z is not None else []
        tgt = np.r_[np.concatenate([targets[f] for f in fs]), [idle_z] * len(idle)]
        sel = lambda c: np.r_[np.concatenate([c[f] for f in fs]), [c[f, 2] for f in idle]]
        q0 = a[:7].copy()
        for _ in range(iters):
            cur = self.tips(side, a)
            err = tgt - sel(cur)
            if np.abs(err).max() < 5e-4:
                break
            J = np.zeros((len(err), 7))
            for j in range(7):
                h = 1e-4 if a[j] + 1e-4 <= hi[j] else -1e-4
                b = a.copy(); b[j] += h
                J[:, j] = (sel(self.tips(side, b)) - sel(cur)) / h
            dq = np.linalg.solve(J.T @ J + (1e-3 + w) * np.eye(7), J.T @ err + w * (q0 - a[:7]))
            a[:7] = np.clip(a[:7] + np.clip(dq, -0.2, 0.2), lo + 1e-4, hi - 1e-4)
        self._ik_cache[key] = a[:7].copy()
        return a[:7].copy()
    P.Planner.ik = ik


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=470)
    ap.add_argument("--clips", default=str(Path(E.__file__).parent / "out" / "clips.json"))
    ap.add_argument("--song", help="rm75-plan/songs file instead of a PIG clip (json clip dict)")
    ap.add_argument("--modes", default="real,nolim")
    ap.add_argument("--out", default="diag/out")
    ap.add_argument("--ik-w", type=float, help="replace the planner IK's pull-to-home weight (default plan: 3e-3, 60 iters)")
    ap.add_argument("--ik-iters", type=int, default=300)
    ap.add_argument("--ik-press", action="store_true", help="IK for the pressed posture instead of the hover posture")
    ap.add_argument("--tag", default="")
    ap.add_argument("--planner", default="plan", help="plan (rm75-plan), plan2 (rm75-plan2) or plan3 (needs --targets)")
    ap.add_argument("--kp-scale", type=float, default=1.0, help="multiply the arm servo stiffness (kv by its sqrt)")
    ap.add_argument("--targets", help="plan3: npz with the executed targets written by rm75-plan3/plan3.py")
    a = ap.parse_args(argv)
    global a_planner, KP_SCALE
    a_planner = a.planner; KP_SCALE = a.kp_scale
    if a.ik_w is not None:
        patch_ik(a.ik_w, a.ik_iters, a.ik_press)
    c = json.loads(a.song) if a.song else json.load(open(a.clips))["clips"][a.clip]
    name = (c.get("name") or f"clip{a.clip}") + a.tag
    g = E.make_seg_env([c], seed=0)
    if a.planner == "plan2":
        import plan2 as Q
        pl = Q.Planner2(g); builder = Q.build
    elif a.planner == "plan5":  # rm75-plan5 'fixed' (CONT+FEAS+HOLD defaults)
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piano-runner/code/rm75-plan5"))
        import plan5 as F
        pl = F.Planner5(g); builder = F.build
    else:
        pl = P.Planner(g); builder = P.build
    kg = pl.ph.bind(pl.task.piano._key_geoms)
    pl.half_w = kg.size[:, 1].copy()
    pl.key_front = kg.xpos[:, 0] + kg.size[:, 0]
    tgt, info = builder(pl)
    if a.planner == "plan3":  # same note/finger assignment as plan; the joint commands come from the sim-in-the-loop search
        tgt = np.load(a.targets)["targets"]
    notes = features(note_list(pl, info))
    geom_check(pl, tgt, notes)
    rows, summ = [], []
    for m in a.modes.split(","):
        L = run(g, pl, tgt, m)
        r, s = analyse(pl, tgt, notes, L, m)
        rows += r; summ.append(s)
        cc = {}
        for x in r:
            cc[x["cause"]] = cc.get(x["cause"], 0) + 1
        s["note_causes"] = cc
        s["notes"] = len(r)
        print(name, json.dumps(s, ensure_ascii=False), flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, clip=c, notes_per_s=c.get("notes_per_s"), kp_scale=KP_SCALE,
                dropped={sd: info.get(sd + "_dropped") for sd in ("right", "left")},
                infeasible={sd: info.get(sd + "_infeasible_moves") for sd in ("right", "left")})
    json.dump(dict(meta=meta, summary=summ, notes=rows), open(out / f"{name}.json", "w"), default=float)


if __name__ == "__main__":
    main()
