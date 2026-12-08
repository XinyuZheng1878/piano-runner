"""plan7: plan5 'fixed' + thumb + phrase-level hand positions + gentler moves (RM75 + L20 sim, research only).

Switches (env, read at import; eval7.py sets the module globals per variant):
  P7_THUMB=1    the L20 thumb plays: it gets a playing posture next to the index finger (tip one white key past the
                index tip, same height) instead of the tucked home pose; idle it goes back to the tucked pose.
                Before plan7 the planners simply never used it (PLAY = index..little); the sim thumb reaches key height.
  P7_ASSIGN=p2|phrase   p2: plan2's onset-by-onset DP + segmenting (as plan5); phrase: phrase_dp.plan() chooses hand
                windows, fingering and anchors for the whole clip at once (fewest shifts, arm speed limit as lateness)
  P7_MOVE=base|lift|liftfit (liftfit: lift only when the lifted move still arrives in time)
                    lift: during every move the shoulder (joint 2) raises the hand by an amount that grows with the
                move (P7_LIFT_FULL rad of largest joint change -> the full plan2 LIFT, 3 cm); fingers holding notes stay
                down, the others are lifted (as base). base: plan5's lifted IK pose, used only for big moves with time
Output is the same fixed (T, 47) target table as plan5 (nothing observed while playing).
"""
import itertools, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rm75-plan5")); sys.path.insert(0, os.path.join(HERE, "..", "rm75-plan2"))
sys.path.insert(0, HERE)
import plan5 as F
import plan2 as Q
import plan as P
import rm75_env as E

THUMB = int(os.environ.get("P7_THUMB", 1))
ASSIGN = os.environ.get("P7_ASSIGN", "phrase")
MOVE = os.environ.get("P7_MOVE", "base")
LIFT_FULL = float(os.environ.get("P7_LIFT_FULL", 0.3))   # rad of largest joint change that gets the full lift
THUMB_REACH = float(os.environ.get("P7_THUMB_REACH", Q.REACH))
W_SHIFT, W_LATE, W_DIST = (float(os.environ.get(k, d)) for k, d in (("P7_W_SHIFT", 1), ("P7_W_LATE", 0.5), ("P7_W_DIST", 0.2)))
PRESS_LAG = int(os.environ.get("P7_PRESS_LAG", 0))      # the finger reaches its press pose this many steps after the onset
WAIT_ARRIVE = int(os.environ.get("P7_WAIT_ARRIVE", 0))  # 1: fingers of the next position stay lifted until the arm arrives
RAD_PER_M = float(os.environ.get("P7_RAD_PER_M", 3.0))   # (IK: 1.7-3.8, typ. 2.4) largest arm joint change per metre of lateral hand travel

LIFT_SIGN = {"right": 1.0, "left": -1.0}  # sign of a joint-2 change that raises the hand (checked in Planner7.__init__)
CH5 = dict(Q.CH); CH5[0] = (5, 0, 11, 10)   # thumb channels in the 16: yaw, root1 (flex), tip, roll
# thumb playing posture (channel values), tip ~24 mm past the index tip on the thumb side, at index-tip height
THUMB_POSE = {"right": {5: 53, 0: 153, 11: 204, 10: 226}, "left": {5: 71, 0: 153, 11: 255, 10: 196}}


def fingers():
    return [0, 1, 2, 3, 4] if THUMB else list(Q.PLAY)


class Planner7(F.Planner5):
    def __init__(self, g):
        super().__init__(g)
        self.thumb_tuck = {s: self.home[Q.SIDE[s][1] + np.array(CH5[0])].copy() for s in Q.SIDE}
        if THUMB:
            for s in Q.SIDE:
                for c, v in THUMB_POSE[s].items():
                    self.home[Q.SIDE[s][1] + c] = np.clip(v, self.lo[Q.SIDE[s][1] + c], self.hi[Q.SIDE[s][1] + c])
        self.off = {s: self._offsets(s) for s in Q.SIDE}
        self.dx = {s: self._dx(s) for s in Q.SIDE}
        for s in Q.SIDE:  # which way joint 2 raises the hand
            a = self.vec(s, self.home); z0 = self.tips(s, a)[1:, 2].mean(); a[1] += 0.05
            LIFT_SIGN[s] = 1.0 if self.tips(s, a)[1:, 2].mean() > z0 else -1.0

    def _offsets(self, side):
        t = self.tips(side, self.vec(side, self.home))
        return {f: float(t[f, 1] - t[1, 1]) for f in fingers()}

    def _dx(self, side):  # neutral tip x relative to the index tip (thumb sits further forward)
        t = self.tips(side, self.vec(side, self.home))
        return {f: float(t[f, 0] - t[1, 0]) for f in range(5)}

    def seg_ik(self, side, fk_map, q_init, iters=80):
        ck = ("seg7", side, None if q_init is None else tuple(np.round(q_init, 4)), tuple(sorted(fk_map.items())))
        if ck not in self._ik_cache:
            self._ik_cache[ck] = self._seg_ik7(side, fk_map, q_init, iters)
        return self._ik_cache[ck]

    def _seg_ik7(self, side, fk_map, q_init, iters):
        """plan5 seg_ik with a variable number of channels per finger (thumb 4, others 3)."""
        ao, ho = Q.SIDE[side]
        qr = q_init if q_init is not None else self.home[ao:ao + 7]
        fs = sorted(fk_map); nf = len(fs)
        T_w = np.array([[self.press_x[fk_map[f]], self.key_y[fk_map[f]], self.key_top[fk_map[f]] + Q.WAIT] for f in fs])
        T_p = np.array([[self.press_x[fk_map[f]], self.key_y[fk_map[f]], self.key_top[fk_map[f]] - self.travel[fk_map[f]] - Q.DEPTH] for f in fs])
        chs = [list(CH5[f]) for f in fs]
        idx = [[7 + c for c in cl] for cl in chs]
        flat = [c for cl in chs for c in cl]; m = len(flat)
        clo = np.array([self.lo[ho + c] for c in flat]); chi = np.array([self.hi[ho + c] for c in flat])
        lo = np.r_[self.lo[ao:ao + 7] + 1e-4, clo, clo]; hi = np.r_[self.hi[ao:ao + 7] - 1e-4, chi, chi]
        mid = 0.5 * (clo + chi)
        cur0 = np.array([self.home[ho + c] for c in flat])
        R0 = self.R0[side]

        def unpack(x):
            a_w = self.vec(side, self.home); a_p = a_w.copy()
            a_w[:7] = a_p[:7] = x[:7]
            a_w[[i for il in idx for i in il]] = x[7:7 + m]; a_p[[i for il in idx for i in il]] = x[7 + m:]
            return a_w, a_p

        def resid(x):
            a_w, a_p = unpack(x)
            tw = self.tips(side, a_w)[fs]
            tp, R = self.fk(side, a_p); tp = tp[fs]
            w = F.rotvec(R @ R0.T)
            reg = 0.0005 * np.r_[(x[7:7 + m] - mid) / 128, (x[7 + m:] - mid) / 128]
            return np.r_[(tw - T_w).ravel(), (tp - T_p).ravel(), Q.ORI_W * w[:2], Q.YAW_W * w[2], reg, F.CONT_W * (x[:7] - qr)]

        n_t = 6 * nf
        steps_ = np.r_[np.full(7, 1e-4), np.full(2 * m, 1.0)]
        x = np.clip(np.r_[self._q0(side, fk_map, q_init), cur0, cur0], lo, hi)
        r = resid(x); c = r @ r; lam = 1e-3
        for _ in range(iters):
            if np.abs(r[:n_t]).max() < 5e-4:
                break
            J = np.zeros((len(r), len(x)))
            for j in range(len(x)):
                h = steps_[j] if x[j] + steps_[j] <= hi[j] else -steps_[j]
                b = x.copy(); b[j] += h; J[:, j] = (resid(b) - r) / h
            A = J.T @ J; gv = J.T @ r
            for _ in range(8):
                xb = np.clip(x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), gv), lo, hi)
                rb = resid(xb)
                if rb @ rb < c:
                    x, r, c, lam = xb, rb, rb @ rb, max(lam / 3, 1e-8); break
                lam *= 4
            else:
                break
        err = float(np.abs(r[:n_t]).max())
        a_w, a_p = unpack(x)
        poses = {f: (a_w[idx[i]].copy(), a_p[idx[i]].copy()) for i, f in enumerate(fs)}
        return x[:7].copy(), poses, err

    def _q0(self, side, fk_map, q_init):
        trg = {f: np.array([self.press_x[k] - Q.NEUTRAL_BACK + (self.dx[side][f] if f == 0 else 0.0), self.key_y[k],
                            self.key_top[k] + Q.NEUTRAL_UP]) for f, k in fk_map.items()}
        return self.hand_ik(side, trg, q_init)[0]


# ------------------------------------------------------------------------------------------------ assignment
def assign_p2(pl, side, notes):
    """plan2.assign with the finger set of this run (thumb optional, up to 5 notes per onset)."""
    if not notes:
        return []
    off = pl.off[side]; fl = fingers()
    reach = lambda f: THUMB_REACH if f == 0 else Q.REACH
    onsets = sorted({n[0] for n in notes})
    groups = [[n for n in notes if n[0] == t] for t in onsets]
    states = []
    for grp in groups:
        keys = sorted({n[2] for n in grp}, key=lambda k: pl.key_y[k])
        cands = {}
        for fs in itertools.combinations(sorted(fl, key=lambda f: off[f]), min(len(keys), len(fl))):
            ks = keys[:len(fs)]
            lo = max(pl.key_y[k] - off[f] - reach(f) for k, f in zip(ks, fs))
            hi = min(pl.key_y[k] - off[f] + reach(f) for k, f in zip(ks, fs))
            if lo > hi:
                continue
            mid = float(np.mean([pl.key_y[k] - off[f] for k, f in zip(ks, fs)]))
            cands[tuple(zip(ks, fs))] = (float(np.clip(mid, lo, hi)), lo, hi)
        if not cands:
            f0 = sorted(fl, key=lambda f: off[f])[0]
            cands[((keys[0], f0),)] = (float(pl.key_y[keys[0]] - off[f0]),) * 3
        states.append(cands)
    hist = [{c: (0.0, None) for c in states[0]}]
    for i in range(1, len(states)):
        cur = {}
        for c, (anc, lo, hi) in states[i].items():
            best = None
            for pc, (cost, _) in hist[-1].items():
                panc = states[i - 1][pc][0]
                d = 0.0 if lo <= panc <= hi else min(abs(panc - lo), abs(panc - hi))
                cc = cost + d + 0.2 * abs(anc - panc) + 0.01 * (len(fl) - len(c))
                if best is None or cc < best[0]:
                    best = (cc, pc)
            cur[c] = best
        hist.append(cur)
    c = min(hist[-1], key=lambda k: hist[-1][k][0])
    choice = [None] * len(states)
    for i in range(len(states) - 1, -1, -1):
        choice[i] = c; c = hist[i][c][1]
    out = []
    for grp, c, cands in zip(groups, choice, states):
        fmap = dict(c)
        for n in grp:
            out.append(dict(t0=n[0], t1=n[1], key=n[2], finger=fmap.get(n[2], -1), anchor=cands[c][0], lo=cands[c][1], hi=cands[c][2]))
    return out


def segments_p2(notes):
    segs = []
    for n in sorted(notes, key=lambda n: n["t0"]):
        s = segs[-1] if segs else None
        if s and s["fk"].get(n["finger"], n["key"]) == n["key"] and max(s["lo"], n["lo"]) <= min(s["hi"], n["hi"]) \
                and all(k != n["key"] or f == n["finger"] for f, k in s["fk"].items()):
            s["fk"][n["finger"]] = n["key"]; s["lo"] = max(s["lo"], n["lo"]); s["hi"] = min(s["hi"], n["hi"])
            s["t1"] = max(s["t1"], n["t1"]); s["last_on"] = n["t0"]; s["notes"].append(n)
        else:
            segs.append(dict(fk={n["finger"]: n["key"]}, lo=n["lo"], hi=n["hi"], t0=n["t0"], t1=n["t1"], last_on=n["t0"], notes=[n]))
    return segs


def move_steps(d):
    """control steps for a lateral hand move of d metres (same rule as the arm glide: min-jerk peak, speed limit)"""
    return int(math.ceil(1.875 * 1.05 * max(RAD_PER_M * d, 0.02) / E.GymEnv.ARM_STEP)) + 1


def assign_phrase(pl, side, raw):
    import phrase_dp as PD
    if not raw:
        return [], []
    notes = [(int(t0), int(t1), int(k)) for t0, t1, k, _ in raw]
    res = PD.plan(notes, pl.key_y, pl.off[side], {f: (THUMB_REACH if f == 0 else Q.REACH) for f in pl.off[side]}, move_steps,
                  dwell=Q.DWELL, w_late=W_LATE, w_shift=W_SHIFT, w_dist=W_DIST, keep="high" if side == "right" else "low")
    segs = []
    for w in res["windows"]:
        lo, hi = w["interval"]
        segs.append(dict(fk={f: k for k, f in w["fingers"].items()}, lo=lo, hi=hi, t0=None, t1=0, last_on=0, notes=[], anchor=w["anchor"]))
    out = []
    for n in res["notes"]:
        d = dict(t0=n["t0"], t1=n["t1"], key=n["key"], finger=n["finger"])
        if n["finger"] >= 0:
            s = segs[n["window"]]; d.update(anchor=s["anchor"], lo=s["lo"], hi=s["hi"])
            s["notes"].append(d); s["t0"] = d["t0"] if s["t0"] is None else min(s["t0"], d["t0"])
            s["t1"] = max(s["t1"], d["t1"]); s["last_on"] = max(s["last_on"], d["t0"])
        out.append(d)
    return out, [s for s in segs if s["notes"]]


# ------------------------------------------------------------------------------------------------ build
def build(pl):
    T = len(pl.task._notes)
    tgt = np.tile(pl.home, (T, 1))
    info = {}
    hs = 30.0
    settle = E.SETTLE
    fl = fingers()
    for side in ("right", "left"):
        ao, ho = Q.SIDE[side]
        raw = P.hand_notes(pl.task, side)
        if ASSIGN == "phrase":
            notes, segs = assign_phrase(pl, side, raw)
        else:
            notes = assign_p2(pl, side, raw)
        info[side] = [n for n in notes if n["finger"] >= 0]
        info[side + "_dropped"] = [n for n in notes if n["finger"] < 0]
        if ASSIGN != "phrase":
            segs = segments_p2(info[side])
        tuck = pl.thumb_tuck[side]
        if THUMB:
            tgt[:, [ho + c for c in CH5[0]]] = tuck
        if not segs:
            info[side + "_segments"] = 0; info[side + "_infeasible_moves"] = 0; info[side + "_late_steps"] = 0
            continue
        q_prev = pl.home[ao:ao + 7]
        for s in segs:
            s["q"], poses, s["ik_err"] = pl.seg_ik(side, s["fk"], q_prev)
            s["pose"] = {f: (w, p, s["ik_err"], w) for f, (w, p) in poses.items()}
            trg = {f: np.array([pl.press_x[k] - Q.NEUTRAL_BACK + (pl.dx[side][f] if f == 0 else 0.0), pl.key_y[k], pl.key_top[k] + Q.WAIT + Q.LIFT]) for f, k in s["fk"].items()}
            s["q_up"], _ = pl.hand_ik(side, trg, s["q"])
            q_prev = s["q"]
            for n in s["notes"]:
                n["ik_err"] = s["ik_err"]
        arm = np.zeros((T, 7)); moving = np.zeros(T, bool)
        peak = 1.875 * 1.05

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
        end0 = max(settle + steps(path0), min(segs[0]["t0"] - 2, T - 1))
        arm[:] = segs[0]["q"]; arm[:settle] = home_q
        glide(path0, settle, min(end0, T - 1)); arm[min(end0, T - 1):] = segs[0]["q"]; segs[0]["arrive"] = end0
        infeasible = late_steps = 0; t_free = min(end0, T - 1)
        for i in range(1, len(segs)):
            prev, nxt = segs[i - 1], segs[i]
            end = max(nxt["t0"] - 1, prev["last_on"] + Q.DWELL + 1)
            earliest = prev["last_on"] + Q.DWELL
            dq = np.abs(nxt["q"] - prev["q"]).max()
            if MOVE in ("lift", "liftfit"):  # raise the hand with the shoulder (joint 2, ~0.55 m/rad) by LIFT scaled with the move
                up = np.zeros(7); up[1] = LIFT_SIGN[side] * Q.LIFT * min(1.0, dq / LIFT_FULL) / 0.55
                path = [prev["q"], prev["q"] + up, nxt["q"] + up, nxt["q"]] if abs(up[1]) > 0.005 else [prev["q"], nxt["q"]]
                if MOVE == "liftfit" and end - earliest < steps(path):  # liftfit: lift only when the move has the time
                    path = [prev["q"], nxt["q"]]
            else:
                path = [prev["q"], prev["q_up"], nxt["q_up"], nxt["q"]]
                if dq < 0.05 or end - earliest < steps(path):
                    path = [prev["q"], nxt["q"]]
            need = steps(path)
            start = max(earliest - (Q.DWELL if end - earliest < need else 0), min(prev["t1"] - 1, end - need), t_free)
            if end - start < need:
                infeasible += 1; late_steps += start + need - end; end = start + need
            start = min(start, end - 1)
            glide(path, start, min(end, T - 1))
            arm[min(end, T - 1):] = nxt["q"]; t_free = max(t_free, end); nxt["arrive"] = end
        info[side + "_infeasible_moves"] = infeasible; info[side + "_late_steps"] = late_steps
        tgt[:, ao:ao + 7] = arm
        bounds = [s["t0"] for s in segs[1:]] + [T]
        starts = [0] + [max(segs[i - 1]["last_on"] + 1, 0) for i in range(1, len(segs))]
        presses = []
        for i, s in enumerate(segs):
            w0 = 0 if i == 0 else min(starts[i], s["t0"] - 1); w1 = bounds[i]
            for f in fl:
                c = [ho + x for x in CH5[f]]
                if f in s["pose"]:
                    tgt[w0:w1, c] = s["pose"][f][0]
                elif f == 0:
                    tgt[w0:w1, c] = tuck
                else:
                    tgt[w0:w1, ho + CH5[f][1]] = Q.IDLE_MCP
            for t in range(w0, w1):
                if moving[t] or (WAIT_ARRIVE and t < s["arrive"]):
                    for f in fl:
                        if f == 0:
                            tgt[t, [ho + x for x in CH5[0]]] = tuck
                        else:
                            tgt[t, ho + CH5[f][1]] = Q.IDLE_MCP
            for n in s["notes"]:
                presses.append((n, s))
        for n, s in presses:  # held notes written last: a later window never lifts a finger that still holds
            f = n["finger"]; wai, prs, _, hov = s["pose"][f]; c = [ho + x for x in CH5[f]]
            lead = int(math.ceil(np.abs(prs - hov).max() / (0.9 * hs)))
            t_p = n["t0"] + PRESS_LAG
            a = max(0, t_p - lead); b = max(t_p + 1, n["t1"] - Q.RELEASE_EARLY)
            for t in range(a, min(t_p, len(tgt))):
                u = (t - a + 1) / max(1, t_p - a)
                tgt[t, c] = hov + u * (prs - hov)
            tgt[t_p:b, c] = prs
        info[side + "_segments"] = len(segs)
        info[side + "_moving_steps"] = int(moving.sum())
    return np.clip(tgt, pl.lo, pl.hi), info
