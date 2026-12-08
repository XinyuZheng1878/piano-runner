"""plan5: research ladder for "how good can a pure (open-loop, precomputed) planner get on the RM75 + L20 sim".

Starts from plan2 (exact static geometry) and adds, each switchable (env P5_*=0/1), the fixes found by the error
analysis (diag/gap.py, diag/codex_study/REPORT.md):
  CONT   IK branch continuity: palm orientation error as a true rotation angle (no flip ambiguity), every segment's
         IK starts from the previous segment and is pulled towards it, no random restarts -> no wrist flips
  FEAS   timing feasible under the per-step speed limits: a minimum-jerk leg peaks at 1.875x the mean speed, so a
         leg gets ceil(1.875 * max joint change / ARM_STEP) steps; legs start earlier instead of being compressed
  HOLD   press events written after all segment windows, so a later segment never overwrites a held note
  FF     arm feedforward from a model of the robot: iterate the arm commands on a rollout of the *robot model*
         so that the arm joints follow the planned joint trajectory (iterative learning on the model, offline).
         FF_CONTACT=0: robot model without any contact (free-space servo dynamics only);
         FF_CONTACT=1: full model incl. key contact (the planner knows the physics, but still only tracks its own
         geometric plan - it never looks at which keys sounded).
The output is a fixed (T, 47) target table: nothing is observed while it is played.

usage: source diag/env.sh; "$PY" piano-runner/code/rm75-plan5/plan5.py --clip 470 [--out x.npz]
"""
import argparse, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rm75-plan2"))
import plan2 as Q
import plan as P
import rm75_env as E

sw = lambda k, d=1: int(os.environ.get("P5_" + k, d))
CONT, FEAS, HOLD, FF, FF_CONTACT = sw("CONT"), sw("FEAS"), sw("HOLD"), sw("FF"), sw("FF_CONTACT", 0)
FF_ITERS = sw("FF_ITERS", 8)
CONT_W = float(os.environ.get("P5_CONT_W", 0.002))  # m per rad: pull of a segment's arm pose towards the previous one


def rotvec(R):
    """rotation vector (axis * angle) of R, valid up to pi"""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * v
    if math.pi - th < 1e-3:  # near pi: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0)); i = int(np.argmax(ax))
        ax = R[:, i] + np.eye(3)[i]; ax /= np.linalg.norm(ax)
        return th * ax
    return th * v / (2 * math.sin(th))


class Planner5(Q.Planner2):
    q_ref = None  # previous segment's arm pose (continuity)

    def _orient(self, side, R):
        w = rotvec(R @ self.R0[side].T)
        return w

    def hand_ik(self, side, targets, q_init, iters=200):
        if not CONT:
            return super().hand_ik(side, targets, q_init, iters)
        key = (side, "c", None if q_init is None else tuple(np.round(q_init, 3)),
               tuple(sorted((f, tuple(np.round(t, 4))) for f, t in targets.items())))
        if key in self._ik_cache:
            return self._ik_cache[key]
        ao, ho = Q.SIDE[side]
        lo, hi = self.lo[ao:ao + 7] + 1e-4, self.hi[ao:ao + 7] - 1e-4
        fs = sorted(targets); tgt = np.concatenate([targets[f] for f in fs]); n = len(tgt)
        qr = q_init if q_init is not None else self.home[ao:ao + 7]

        def resid(a):
            tips, R = self.fk(side, a); w = self._orient(side, R)
            return np.r_[np.concatenate([tips[f] for f in fs]) - tgt, Q.ORI_W * w[:2], Q.YAW_W * w[2], CONT_W * (a[:7] - qr)]

        a = self.vec(side, self.home); a[:7] = np.clip(qr, lo, hi)
        r = resid(a); c = r @ r; lam = 1e-3
        for _ in range(iters):
            if np.abs(r[:n]).max() < 3e-4:
                break
            J = np.zeros((len(r), 7))
            for j in range(7):
                h = 1e-4 if a[j] + 1e-4 <= hi[j] else -1e-4
                b = a.copy(); b[j] += h; J[:, j] = (resid(b) - r) / h
            A = J.T @ J; gv = J.T @ r
            for _ in range(8):
                b = a.copy(); b[:7] = np.clip(a[:7] - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), gv), lo, hi)
                rb = resid(b)
                if rb @ rb < c:
                    a, r, c, lam = b, rb, rb @ rb, max(lam / 3, 1e-7); break
                lam *= 4
            else:
                break
        out = (a[:7].copy(), float(np.abs(r[:n]).max()))
        self._ik_cache[key] = out
        return out

    def seg_ik(self, side, fk_map, q_init, iters=80):
        if not CONT:
            return super().seg_ik(side, fk_map, q_init, iters)
        ck = ("seg", side, None if q_init is None else tuple(np.round(q_init, 4)), tuple(sorted(fk_map.items())))
        if ck in self._ik_cache:
            return self._ik_cache[ck]
        self._ik_cache[ck] = out = self._seg_ik5(side, fk_map, q_init, iters)
        return out

    def _seg_ik5(self, side, fk_map, q_init, iters=80):
        qr = q_init if q_init is not None else self.home[Q.SIDE[side][0]:Q.SIDE[side][0] + 7]
        """Arm joints and, for every finger f -> key k of the segment, two finger poses (wait above the key, press
        below its bottom), solved together: all tips on their targets, palm facing down, finger channels kept
        away from their limits. Returns q (7), {f: (wait 3 ch, press 3 ch)}, max tip error."""
        ao, ho = Q.SIDE[side]
        fs = sorted(fk_map)
        T_w = np.array([[self.press_x[k], self.key_y[k], self.key_top[k] + Q.WAIT] for f, k in sorted(fk_map.items())])
        T_p = np.array([[self.press_x[k], self.key_y[k], self.key_top[k] - self.travel[k] - Q.DEPTH] for f, k in sorted(fk_map.items())])
        idx = [[7 + c for c in Q.CH[f]] for f in fs]
        clo = np.array([[self.lo[ho + c] for c in Q.CH[f]] for f in fs]); chi = np.array([[self.hi[ho + c] for c in Q.CH[f]] for f in fs])
        lo = np.r_[self.lo[ao:ao + 7] + 1e-4, clo.ravel(), clo.ravel()]
        hi = np.r_[self.hi[ao:ao + 7] - 1e-4, chi.ravel(), chi.ravel()]
        mid = 0.5 * (clo + chi).ravel()
        R0 = self.R0[side]
        nf = len(fs)

        def unpack(x):
            a_w = self.vec(side, self.home); a_p = a_w.copy()
            a_w[:7] = a_p[:7] = x[:7]
            cw = x[7:7 + 3 * nf].reshape(nf, 3); cp = x[7 + 3 * nf:].reshape(nf, 3)
            for i in range(nf):
                a_w[idx[i]] = cw[i]; a_p[idx[i]] = cp[i]
            return a_w, a_p

        def resid(x):
            a_w, a_p = unpack(x)
            tw = self.tips(side, a_w)[fs]
            tp, R = self.fk(side, a_p); tp = tp[fs]
            w = rotvec(R @ R0.T)
            reg = 0.0005 * np.r_[(x[7:7 + 3 * nf] - mid) / 128, (x[7 + 3 * nf:] - mid) / 128]
            return np.r_[(tw - T_w).ravel(), (tp - T_p).ravel(), Q.ORI_W * w[:2], Q.YAW_W * w[2], reg, CONT_W * (x[:7] - qr)]

        n_t = 6 * nf
        steps_ = np.r_[np.full(7, 1e-4), np.full(6 * nf, 1.0)]

        def solve(x):
            x = np.clip(x, lo, hi); r = resid(x); c = r @ r; lam = 1e-3
            for _ in range(iters):
                if np.abs(r[:n_t]).max() < 5e-4:
                    break
                J = np.zeros((len(r), len(x)))
                for j in range(len(x)):
                    h = steps_[j] if x[j] + steps_[j] <= hi[j] else -steps_[j]
                    b = x.copy(); b[j] += h
                    J[:, j] = (resid(b) - r) / h
                A = J.T @ J; gv = J.T @ r
                for _ in range(8):
                    xb = np.clip(x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), gv), lo, hi)
                    rb = resid(xb)
                    if rb @ rb < c:
                        x, r, c, lam = xb, rb, rb @ rb, max(lam / 3, 1e-8); break
                    lam *= 4
                else:
                    break
            return x, float(np.abs(r[:n_t]).max())

        # start: hand pose from the neutral-tip IK, fingers at the neutral posture
        trg = {f: np.array([self.press_x[k] - Q.NEUTRAL_BACK, self.key_y[k], self.key_top[k] + Q.NEUTRAL_UP]) for f, k in fk_map.items()}
        q0, _ = self.hand_ik(side, trg, q_init)
        c0 = np.concatenate([self.home[[ho + c for c in Q.CH[f]]] for f in fs])
        best = None
        for qs in [q0]:
            x, err = solve(np.r_[qs, c0, c0])
            if best is None or err < best[1]:
                best = (x, err)
            if err < 1e-3:
                break
        x, err = best
        a_w, a_p = unpack(x)
        poses = {f: (a_w[idx[i]].copy(), a_p[idx[i]].copy()) for i, f in enumerate(fs)}
        return x[:7].copy(), poses, err


def _patch_seg_resid():
    """plan2.seg_ik builds its residual inline; with CONT, redefine the orientation residual it uses via fk()."""
    pass


def build(pl):
    T = len(pl.task._notes)
    if FEAS:
        Q_steps_factor = 1.875 * 1.05
    tgt, info = _build2(pl)
    return tgt, info


def _build2(pl):
    """plan2.build with the FEAS / HOLD switches (copied so plan2 stays untouched)."""
    T = len(pl.task._notes)
    tgt = np.tile(pl.home, (T, 1))
    info = {}
    hs = 30.0
    settle = E.SETTLE if hasattr(E, "SETTLE") else 10
    for side in ("right", "left"):
        ao, ho = Q.SIDE[side]
        notes = Q.assign(pl, side, P.hand_notes(pl.task, side))
        info[side] = [n for n in notes if n["finger"] >= 0]
        info[side + "_dropped"] = [n for n in notes if n["finger"] < 0]
        notes = info[side]
        if not notes:
            continue
        segs = []
        for n in sorted(notes, key=lambda n: n["t0"]):
            s = segs[-1] if segs else None
            if s and s["fk"].get(n["finger"], n["key"]) == n["key"] and max(s["lo"], n["lo"]) <= min(s["hi"], n["hi"]) \
                    and all(k != n["key"] or f == n["finger"] for f, k in s["fk"].items()):
                s["fk"][n["finger"]] = n["key"]; s["lo"] = max(s["lo"], n["lo"]); s["hi"] = min(s["hi"], n["hi"])
                s["t1"] = max(s["t1"], n["t1"]); s["last_on"] = n["t0"]; s["notes"].append(n)
            else:
                segs.append(dict(fk={n["finger"]: n["key"]}, lo=n["lo"], hi=n["hi"], t0=n["t0"], t1=n["t1"],
                                 last_on=n["t0"], notes=[n]))
        q_prev = pl.home[ao:ao + 7] if CONT else None
        for s in segs:
            s["q"], poses, s["ik_err"] = pl.seg_ik(side, s["fk"], q_prev)
            s["pose"] = {f: (w, p, s["ik_err"], w) for f, (w, p) in poses.items()}
            trg = {f: np.array([pl.press_x[k], pl.key_y[k], pl.key_top[k] + Q.WAIT + Q.LIFT]) for f, k in s["fk"].items()}
            s["q_up"], _ = pl.hand_ik(side, {f: v - np.array([Q.NEUTRAL_BACK, 0, 0]) for f, v in trg.items()}, s["q"])
            q_prev = s["q"]
            for n in s["notes"]:
                n["ik_err"] = s["ik_err"]
        arm = np.zeros((T, 7)); moving = np.zeros(T, bool)
        peak = 1.875 * 1.05 if FEAS else 1.0 / 0.8

        def glide(q_list, t_start, t_end):
            d = np.array([np.abs(q_list[i + 1] - q_list[i]).max() for i in range(len(q_list) - 1)]) + 1e-6
            cuts = t_start + np.r_[0, np.cumsum(d) / d.sum()] * (t_end - t_start)
            for t in range(int(t_start), int(t_end) + 1):
                i = min(int(np.searchsorted(cuts, t, side="right")) - 1, len(d) - 1)
                u = np.clip((t - cuts[i]) / max(cuts[i + 1] - cuts[i], 1e-6), 0, 1)
                w = u * u * u * (10 - 15 * u + 6 * u * u)
                arm[t] = (1 - w) * q_list[i] + w * q_list[i + 1]
            moving[int(t_start):int(t_end) + 1] = True

        def steps(qs):
            return int(sum(math.ceil(peak * np.abs(qs[i + 1] - qs[i]).max() / E.GymEnv.ARM_STEP) for i in range(len(qs) - 1))) + 1

        home_q = pl.home[ao:ao + 7]
        path0 = [home_q, segs[0]["q_up"], segs[0]["q"]]
        t_first = settle if FEAS else 0
        end0 = max(t_first + steps(path0), min(segs[0]["t0"] - 2, T - 1))
        arm[:] = segs[0]["q"]; arm[:t_first] = home_q
        glide(path0, t_first, min(end0, T - 1)); arm[min(end0, T - 1):] = segs[0]["q"]
        infeasible = 0; t_free = min(end0, T - 1)
        for i in range(1, len(segs)):
            prev, nxt = segs[i - 1], segs[i]
            end = max(nxt["t0"] - 1, prev["last_on"] + Q.DWELL + 1)
            earliest = prev["last_on"] + Q.DWELL
            path = [prev["q"], prev["q_up"], nxt["q_up"], nxt["q"]]
            if np.abs(nxt["q"] - prev["q"]).max() < 0.05 or end - earliest < steps(path):
                path = [prev["q"], nxt["q"]]
            need = steps(path)
            if FEAS:
                start = max(earliest - (Q.DWELL if end - earliest < need else 0), min(prev["t1"] - 1, end - need), t_free)
                if end - start < need:  # not enough time even leaving early: arrive late, never compress
                    infeasible += 1; end = start + need
            else:
                start = max(earliest, min(prev["t1"] - 1, end - need))
            start = min(start, end - 1)
            glide(path, start, min(end, T - 1))
            arm[min(end, T - 1):] = nxt["q"]; t_free = max(t_free, end)
        info[side + "_infeasible_moves"] = infeasible
        tgt[:, ao:ao + 7] = arm
        bounds = [s["t0"] for s in segs[1:]] + [T]
        starts = [0] + [max(segs[i - 1]["last_on"] + 1, 0) for i in range(1, len(segs))]
        presses = []
        for i, s in enumerate(segs):
            w0 = 0 if i == 0 else min(starts[i], s["t0"] - 1); w1 = bounds[i]
            for f in Q.PLAY:
                c = [ho + x for x in Q.CH[f]]
                if f in s["pose"]:
                    tgt[w0:w1, c] = s["pose"][f][0]
                else:
                    tgt[w0:w1, ho + Q.CH[f][1]] = Q.IDLE_MCP
            for t in range(w0, w1):
                if moving[t]:
                    for f in Q.PLAY:
                        tgt[t, ho + Q.CH[f][1]] = Q.IDLE_MCP
            for n in s["notes"]:
                presses.append((n, s))
            if not HOLD:
                _write_presses(tgt, ho, presses, hs); presses = []
        if HOLD:
            _write_presses(tgt, ho, presses, hs)
        info[side + "_segments"] = len(segs)
    return np.clip(tgt, pl.lo, pl.hi), info


def _write_presses(tgt, ho, presses, hs):
    for n, s in presses:
        f = n["finger"]; wai, prs, _, hov = s["pose"][f]; c = [ho + x for x in Q.CH[f]]
        lead = int(math.ceil(np.abs(prs - hov).max() / (0.9 * hs)))
        a = max(0, n["t0"] - lead); b = max(n["t0"] + 1, n["t1"] - Q.RELEASE_EARLY)
        for t in range(a, n["t0"]):
            u = (t - a + 1) / max(1, n["t0"] - a)
            tgt[t, c] = hov + u * (prs - hov)
        tgt[n["t0"]:b, c] = prs


# ---------------------------------------------------------------------------------------------- arm feedforward
ARM = np.r_[0:7, 23:30]


def rollout(g, tgt, contact=True):
    """play tgt on the model; returns arm joint positions (T, 14) indexed like tgt (NaN where not executed)"""
    ph = g._env.physics
    ct, ca = ph.model.geom_contype.copy(), ph.model.geom_conaffinity.copy()
    q = np.full((len(tgt), 14), np.nan)
    try:
        g.reset(); ph = g._env.physics
        if not contact:
            ph.model.geom_contype[:] = 0; ph.model.geom_conaffinity[:] = 0
        hands = (g.task.right_hand, g.task.left_hand)
        while True:
            t = min(g.task._t_idx, len(tgt) - 1)
            _, _, te, tr, inf = g.step(P.to_action(g, tgt[t]))
            ph = g._env.physics
            q[t] = np.r_[ph.bind(hands[0].joints[:7]).qpos, ph.bind(hands[1].joints[:7]).qpos]
            if te or tr or inf.get("physics_error"):
                break
    finally:
        ph = g._env.physics
        ph.model.geom_contype[:] = ct; ph.model.geom_conaffinity[:] = ca
    return q


def limit(g, cmd, q0):
    """the per-step speed limit the env applies, done in the plan so the plan is what gets executed"""
    out = cmd.copy(); prev = q0.copy()
    for t in range(len(out)):
        prev = prev + np.clip(out[t, ARM] - prev, -g.ARM_STEP, g.ARM_STEP); out[t, ARM] = prev
    return out


def feedforward(g, tgt, contact, iters=FF_ITERS, gain=float(os.environ.get("P5_FF_GAIN", 0.2)), lead=int(os.environ.get("P5_FF_LEAD", 1))):
    """iterative learning on the model: shift the arm commands by the (lead-step ahead) tracking error of the
    previous rollout; commands kept within the speed limit"""
    want = tgt[:, ARM].copy(); q0 = g.home[ARM]
    cmd = limit(g, tgt, q0); hist = []; best = (np.inf, cmd)
    for k in range(iters + 1):
        q = rollout(g, cmd, contact)
        ok = ~np.isnan(q[:, 0])
        e = np.where(ok[:, None], want - q, 0.0)
        err = float(np.abs(e[ok]).max(1).mean()); hist.append(err)
        if err < best[0]:
            best = (err, cmd.copy())
        if k == iters:
            break
        es = np.r_[e[lead:], np.zeros((lead, 14))]
        nc = cmd.copy(); nc[:, ARM] = np.clip(cmd[:, ARM] + gain * es, g.lo[ARM], g.hi[ARM])
        cmd = limit(g, nc, q0)
    return best[1], hist


def score_arm_ideal(g, tgt):
    """diagnostic only: arm joints clamped to their servo targets every physics substep (perfect arm tracking)"""
    orig = g.task.before_substep
    hands = (g.task.right_hand, g.task.left_hand)

    def ideal(physics, action, rs):
        orig(physics, action, rs)
        for h in hands:
            physics.bind(h.joints[:7]).qpos = physics.bind(h.actuators[:7]).ctrl
            physics.bind(h.joints[:7]).qvel = 0
    g.task.before_substep = ideal
    try:
        return P.score(g, tgt)
    finally:
        g.task.before_substep = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=470)
    ap.add_argument("--clips", default=str(os.path.join(os.path.dirname(E.__file__), "out", "clips.json")))
    ap.add_argument("--out")
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0)
    pl = Planner5(g)
    tgt, info = build(pl)
    d = np.abs(np.diff(tgt[10:, ARM], axis=0))
    viol = int((d > E.GymEnv.ARM_STEP + 1e-9).sum())
    if viol and os.environ.get("P5_DEBUG"):
        print("violations at", [(int(t) + 10, int(j)) for t, j in zip(*np.where(d > E.GymEnv.ARM_STEP + 1e-9))])
    f0 = P.score(g, tgt)
    res = dict(clip=a.clip, sw=dict(CONT=CONT, FEAS=FEAS, HOLD=HOLD, FF=FF, FF_CONTACT=FF_CONTACT), f1_noff=f0[0],
               arm_step_violations=viol, max_arm_jump=float(d.max()),
               infeasible_moves=info.get("right_infeasible_moves", 0) + info.get("left_infeasible_moves", 0))
    if FF:
        tgt, hist = feedforward(g, tgt, bool(FF_CONTACT))
        res["ff_track_err"] = [round(x, 4) for x in hist]
    f1, tp, fp, fn = P.score(g, tgt)
    res.update(f1=f1, tp=tp, fp=fp, fn=fn)
    if sw("IDEAL", 0):
        res["f1_arm_ideal"] = score_arm_ideal(g, tgt)[0]
    print(json.dumps(res), flush=True)
    if a.out:
        np.savez(a.out, targets=tgt)


if __name__ == "__main__":
    main()
