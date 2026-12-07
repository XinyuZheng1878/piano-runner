"""Score-driven motion plan v2 for the RM75 + L20 sim (rm75_env). Same output as rm75-plan/plan.py: (T, 47) absolute
targets indexed like task._notes, and per-hand note lists (t0, t1, key, finger, anchor).

What changed against plan.py (each point fixes an error class measured by code/diag/diagnose.py):
  * hand pose: arm IK places the *neutral* fingertips of the fingers a segment uses over their keys, keeps the hand
    orientation of the home pose (palm down, fingers along the keys) and runs to convergence (no pull to home);
  * finger IK: every note gets its own finger pose from 3 finger channels (side swing, knuckle, distal) - the tip
    is put exactly over the key's press point for the hover pose and below the key bottom for the press pose,
    so the press goes straight down instead of sweeping the tip forward off the key;
  * press point: middle of the exposed front part of white keys, front part of black keys;
  * press timing: the descent starts early enough for the L20 speed limit (HAND_STEP per step);
  * hold: the finger keeps the press pose (tip target fixed), no further curl;
  * idle fingers of a hand are lifted; fingers used in a segment wait at their key's hover pose;
  * finger assignment: a finger may sit up to REACH off its neutral lateral position (side swing corrects it),
    instead of a 2 cm misfit nobody corrects.

usage: python plan2.py --clip 470 [--out plan2_470.npz]
"""
import argparse, itertools, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rm75-plan"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "controller-baseline"))
import rm75_env as E
import plan as P

FINGERS = P.FINGERS
PLAY = [1, 2, 3, 4]                       # index..little (the L20 thumb sits in front of the ring finger, high)
CH = {f: (5 + f, f, 11 + f) for f in PLAY}  # positions in the 16 hand channels: side swing, knuckle, distal
SIDE = P.SIDE
env = lambda k, d: float(os.environ.get(k, d))
REACH = env("P2_REACH", 0.010)            # lateral correction a finger may make by side swing (m)
HOVER = env("P2_HOVER", 0.004)            # fingertip above the key top just before the press (m)
WAIT = env("P2_WAIT", 0.010)              # fingertip above the key top while waiting for its next note (m)
DEPTH = env("P2_DEPTH", 0.004)            # press target below the key's bottom (m)
NEUTRAL_UP = env("P2_NEUTRAL_UP", 0.0)    # neutral (hand-pose) fingertips above the key tops (m)
NEUTRAL_BACK = env("P2_NEUTRAL_BACK", 0.040)  # neutral fingertips this far behind the press point: the finger's
                                          # vertical reach is largest ~3-6 cm ahead of its neutral tip
IDLE_MCP = env("P2_IDLE_MCP", 245)        # knuckle command of an unused finger (lifted)
NEUTRAL_MCP = env("P2_NEUTRAL_MCP", 170)  # knuckle command of the neutral posture used for the hand pose
ORI_W = env("P2_ORI_W", 0.03)             # m per rad: weight of palm tilt (keep facing down) in the arm IK
YAW_W = env("P2_YAW_W", 0.005)            # m per rad: weight of turning about the vertical
WHITE_PRESS = env("P2_WHITE_PRESS", 0.5)  # press point on white keys, fraction of the exposed front part (0 back, 1 front)
BLACK_PRESS = env("P2_BLACK_PRESS", 0.75) # press point on black keys, fraction of the key length from its back
SEG_TOL = env("P2_SEG_TOL", 0.004)
DWELL = int(env("P2_DWELL", 2))           # steps a pressed key is held before the hand moves on
LIFT = env("P2_LIFT", 0.030)              # the hand travels between positions this much higher (m)
RELEASE_EARLY = int(env("P2_RELEASE_EARLY", 1))


class Planner2(P.Planner):
    def __init__(self, g):
        super().__init__(g)
        kg = self.ph.bind(self.task.piano._key_geoms)
        self.key_hx = kg.size[:, 0].copy(); self.key_hw = kg.size[:, 1].copy()
        bl = np.where(self.black)[0]
        black_front = float((kg.xpos[bl, 0] + kg.size[bl, 0]).max()) if len(bl) else -1.0
        white_front = kg.xpos[:, 0] + kg.size[:, 0]
        self.press_x = np.where(self.black,
                                kg.xpos[:, 0] - kg.size[:, 0] + 2 * kg.size[:, 0] * BLACK_PRESS,
                                black_front + WHITE_PRESS * (white_front - black_front))
        self.travel = np.where(self.black, 0.008, 0.010)
        for side in SIDE:  # neutral finger posture for the hand pose
            ao, ho = SIDE[side]
            for f in PLAY:
                self.home[ho + CH[f][1]] = NEUTRAL_MCP
        self.lo, self.hi = g.lo, g.hi
        self.R0 = {s: self.fk(s, self.vec(s, self.home))[1] for s in SIDE}
        self.off = {s: self.finger_offsets(s) for s in SIDE}

    def vec(self, side, v47):
        ao, ho = SIDE[side]
        return np.r_[v47[ao:ao + 7], v47[ho:ho + 16]].copy()

    def fk(self, side, a23):
        tips = self.tips(side, a23)  # sets qpos + forward
        R = self.ph.named.data.xmat[f"{side}_rm75_l20/{side}_l20_base_link"].reshape(3, 3).copy()
        return tips, R

    # ------------------------------------------------------------------ arm: hand pose for a segment
    def hand_ik(self, side, targets, q_init, iters=200):
        """targets {finger: xyz of its neutral tip}. Palm kept facing down as at home (tilt weighted ORI_W m/rad),
        turning about the vertical allowed (weighted YAW_W). Levenberg-Marquardt from several starts, best kept."""
        key = (side, tuple(sorted((f, tuple(np.round(t, 4))) for f, t in targets.items())))
        if key in self._ik_cache:
            return self._ik_cache[key]
        ao, ho = SIDE[side]
        lo, hi = self.lo[ao:ao + 7] + 1e-4, self.hi[ao:ao + 7] - 1e-4
        fs = sorted(targets); tgt = np.concatenate([targets[f] for f in fs]); n = len(tgt)
        R0 = self.R0[side]

        def resid(a):
            tips, R = self.fk(side, a)
            Re = R @ R0.T  # rotation from home orientation to current, world frame
            w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) * 0.5
            return np.r_[np.concatenate([tips[f] for f in fs]) - tgt, ORI_W * w[:2], YAW_W * w[2]]

        def solve(q0):
            a = self.vec(side, self.home); a[:7] = np.clip(q0, lo, hi)
            r = resid(a); c = r @ r; lam = 1e-3
            for _ in range(iters):
                if np.abs(r[:n]).max() < 3e-4:
                    break
                J = np.zeros((len(r), 7))
                for j in range(7):
                    h = 1e-4 if a[j] + 1e-4 <= hi[j] else -1e-4
                    b = a.copy(); b[j] += h
                    J[:, j] = (resid(b) - r) / h
                A = J.T @ J; gvec = J.T @ r
                for _ in range(8):
                    b = a.copy(); b[:7] = np.clip(a[:7] - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), gvec), lo, hi)
                    rb = resid(b)
                    if rb @ rb < c:
                        a, r, c, lam = b, rb, rb @ rb, max(lam / 3, 1e-7); break
                    lam *= 4
                else:
                    break
            return a[:7].copy(), float(np.abs(r[:n]).max())

        starts = ([q_init] if q_init is not None else []) + [self.home[ao:ao + 7]]
        rng = np.random.default_rng(len(self._ik_cache))
        best = None
        for i in range(8):
            q0 = starts[i] if i < len(starts) else self.home[ao:ao + 7] + rng.normal(0, 0.5, 7)
            q, err = solve(q0)
            if best is None or err < best[1]:
                best = (q, err)
            if best[1] < 1e-3 and i >= len(starts) - 1:
                break
        self._ik_cache[key] = best
        return best

    # ------------------------------------------------------------------ arm + fingers of a segment together
    def seg_ik(self, side, fk_map, q_init, iters=80):
        """Arm joints and, for every finger f -> key k of the segment, two finger poses (wait above the key, press
        below its bottom), solved together: all tips on their targets, palm facing down, finger channels kept
        away from their limits. Returns q (7), {f: (wait 3 ch, press 3 ch)}, max tip error."""
        ao, ho = SIDE[side]
        fs = sorted(fk_map)
        T_w = np.array([[self.press_x[k], self.key_y[k], self.key_top[k] + WAIT] for f, k in sorted(fk_map.items())])
        T_p = np.array([[self.press_x[k], self.key_y[k], self.key_top[k] - self.travel[k] - DEPTH] for f, k in sorted(fk_map.items())])
        idx = [[7 + c for c in CH[f]] for f in fs]
        clo = np.array([[self.lo[ho + c] for c in CH[f]] for f in fs]); chi = np.array([[self.hi[ho + c] for c in CH[f]] for f in fs])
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
            Re = R @ R0.T
            w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) * 0.5
            reg = 0.0005 * np.r_[(x[7:7 + 3 * nf] - mid) / 128, (x[7 + 3 * nf:] - mid) / 128]
            return np.r_[(tw - T_w).ravel(), (tp - T_p).ravel(), ORI_W * w[:2], YAW_W * w[2], reg]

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
        trg = {f: np.array([self.press_x[k] - NEUTRAL_BACK, self.key_y[k], self.key_top[k] + NEUTRAL_UP]) for f, k in fk_map.items()}
        q0, _ = self.hand_ik(side, trg, q_init)
        c0 = np.concatenate([self.home[[ho + c for c in CH[f]]] for f in fs])
        best = None
        for qs in [q0] + ([q_init] if q_init is not None else []):
            x, err = solve(np.r_[qs, c0, c0])
            if best is None or err < best[1]:
                best = (x, err)
            if err < 1e-3:
                break
        x, err = best
        a_w, a_p = unpack(x)
        poses = {f: (a_w[idx[i]].copy(), a_p[idx[i]].copy()) for i, f in enumerate(fs)}
        return x[:7].copy(), poses, err

def assign(pl, side, notes):
    """DP over the hand's lateral anchor (y of the index tip in the neutral posture). Each finger may sit up to REACH
    off its neutral lateral position; cost = hand travel + lateral corrections."""
    if not notes:
        return []
    off = pl.off[side]
    onsets = sorted({n[0] for n in notes})
    groups = [[n for n in notes if n[0] == t] for t in onsets]
    states = []
    for grp in groups:
        keys = sorted({n[2] for n in grp}, key=lambda k: pl.key_y[k])
        cands = {}
        for fs in itertools.combinations(sorted(PLAY, key=lambda f: off[f]), min(len(keys), 4)):
            ks = keys[:len(fs)]
            lo = max(pl.key_y[k] - off[f] - REACH for k, f in zip(ks, fs))
            hi = min(pl.key_y[k] - off[f] + REACH for k, f in zip(ks, fs))
            if lo > hi:
                continue
            mid = float(np.mean([pl.key_y[k] - off[f] for k, f in zip(ks, fs)]))
            cands[tuple(zip(ks, fs))] = (float(np.clip(mid, lo, hi)), lo, hi)
        if not cands:  # wider than one hand: play the outer notes' best pair, drop the rest
            ks = [keys[0]]; cands[((keys[0], PLAY[0]),)] = (float(pl.key_y[keys[0]] - off[PLAY[0]]),) * 3
        states.append(cands)
    hist = [{c: (0.0, None) for c in states[0]}]
    for i in range(1, len(states)):
        cur = {}
        for c, (anc, lo, hi) in states[i].items():
            best = None
            for pc, (cost, _) in hist[-1].items():
                panc = states[i - 1][pc][0]
                d = 0.0 if lo <= panc <= hi else min(abs(panc - lo), abs(panc - hi))
                cc = cost + d + 0.2 * abs(anc - panc) + 0.01 * (4 - len(c))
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
            out.append(dict(t0=n[0], t1=n[1], key=n[2], finger=fmap.get(n[2], -1), anchor=cands[c][0],
                            lo=cands[c][1], hi=cands[c][2]))
    return out


def build(pl):
    T = len(pl.task._notes)
    tgt = np.tile(pl.home, (T, 1))
    info = {}
    hs = P.HAND_STEP if hasattr(P, "HAND_STEP") else 30.0
    for side in ("right", "left"):
        ao, ho = SIDE[side]
        notes = [n for n in assign(pl, side, P.hand_notes(pl.task, side))]
        info[side] = [n for n in notes if n["finger"] >= 0]
        info[side + "_dropped"] = [n for n in notes if n["finger"] < 0]
        notes = info[side]
        if not notes:
            continue
        # segments: one hand pose while every finger keeps one key and a common anchor fits all of them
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
        q_prev = None
        for s in segs:
            s["q"], poses, s["ik_err"] = pl.seg_ik(side, s["fk"], q_prev)
            s["pose"] = {f: (w, p, s["ik_err"], w) for f, (w, p) in poses.items()}
            trg = {f: np.array([pl.press_x[k], pl.key_y[k], pl.key_top[k] + WAIT + LIFT]) for f, k in s["fk"].items()}
            s["q_up"], _ = pl.hand_ik(side, {f: v - np.array([NEUTRAL_BACK, 0, 0]) for f, v in trg.items()}, s["q"])
            q_prev = s["q"]
            for n in s["notes"]:
                n["ik_err"] = s["ik_err"]; n["finger_err"] = s["ik_err"]
        # arm: hold each segment's pose, glide (minimum jerk) between them, respecting the arm speed limit
        arm = np.zeros((T, 7))
        moving = np.zeros(T, bool)

        def glide(q_list, t_start, t_end):
            """through the poses q_list (minimum jerk per leg, legs timed by their largest joint change)"""
            d = np.array([np.abs(q_list[i + 1] - q_list[i]).max() for i in range(len(q_list) - 1)]) + 1e-6
            cuts = t_start + np.r_[0, np.cumsum(d) / d.sum()] * (t_end - t_start)
            for t in range(int(t_start), int(t_end) + 1):
                i = min(int(np.searchsorted(cuts, t, side="right")) - 1, len(d) - 1)
                u = np.clip((t - cuts[i]) / max(cuts[i + 1] - cuts[i], 1e-6), 0, 1)
                w = u * u * u * (10 - 15 * u + 6 * u * u)
                arm[t] = (1 - w) * q_list[i] + w * q_list[i + 1]
            moving[int(t_start):int(t_end) + 1] = True

        def steps(qs):
            return int(sum(math.ceil(np.abs(qs[i + 1] - qs[i]).max() / (0.8 * E.GymEnv.ARM_STEP)) for i in range(len(qs) - 1))) + 1

        home_q = pl.home[ao:ao + 7]
        path0 = [home_q, segs[0]["q_up"], segs[0]["q"]]
        end0 = max(steps(path0), min(segs[0]["t0"] - 2, T - 1))
        arm[:] = segs[0]["q"]
        glide(path0, 0, end0)
        arm[end0:] = segs[0]["q"]
        for i in range(1, len(segs)):
            prev, nxt = segs[i - 1], segs[i]
            end = max(nxt["t0"] - 1, prev["last_on"] + DWELL + 1)
            earliest = prev["last_on"] + DWELL  # a pressed key is held at least DWELL steps before the hand leaves
            path = [prev["q"], prev["q_up"], nxt["q_up"], nxt["q"]]
            if np.abs(nxt["q"] - prev["q"]).max() < 0.05 or end - earliest < steps(path):
                path = [prev["q"], nxt["q"]]  # tiny shift or no time: straight over
            need = steps(path)
            start = max(earliest, min(prev["t1"] - 1, end - need))
            start = min(start, end - 1)
            glide(path, start, min(end, T - 1))
            arm[min(end, T - 1):] = nxt["q"]
        tgt[:, ao:ao + 7] = arm
        # fingers: per segment window, idle fingers lifted, used fingers hover over their key, press for each note
        bounds = [s["t0"] for s in segs[1:]] + [T]
        starts = [0] + [max(segs[i - 1]["last_on"] + 1, 0) for i in range(1, len(segs))]
        for i, s in enumerate(segs):
            w0 = 0 if i == 0 else min(starts[i], s["t0"] - 1)
            w1 = bounds[i]
            for f in PLAY:
                c = [ho + x for x in CH[f]]
                if f in s["pose"]:
                    tgt[w0:w1, c] = s["pose"][f][0]
                else:
                    tgt[w0:w1, ho + CH[f][1]] = IDLE_MCP
            for t in range(w0, w1):  # fingers lifted while the arm travels
                if moving[t]:
                    for f in PLAY:
                        tgt[t, ho + CH[f][1]] = IDLE_MCP
            for n in s["notes"]:
                f = n["finger"]; wai, prs, _, hov = s["pose"][f]; c = [ho + x for x in CH[f]]
                lead = int(math.ceil(np.abs(prs - hov).max() / (0.9 * hs)))
                a = max(0, n["t0"] - lead); b = max(n["t0"] + 1, n["t1"] - RELEASE_EARLY)
                for t in range(a, n["t0"]):
                    u = (t - a + 1) / max(1, n["t0"] - a)
                    tgt[t, c] = hov + u * (prs - hov)
                tgt[n["t0"]:b, c] = prs
                # held notes may outlast the segment window: keep pressing until released
        info[side + "_segments"] = len(segs)
    return np.clip(tgt, pl.lo, pl.hi), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=470)
    ap.add_argument("--clips", default=os.path.join(os.path.dirname(__file__), "..", "controller-baseline", "out", "clips.json"))
    ap.add_argument("--out")
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0)
    pl = Planner2(g)
    tgt, info = build(pl)
    f1, tp, fp, fn = P.score(g, tgt)
    errs = [n["ik_err"] for s in ("right", "left") for n in info[s]]
    ferr = [n["finger_err"] for s in ("right", "left") for n in info[s]]
    print(f"clip {a.clip}: F1 {f1}  tp {tp} fp {fp} fn {fn}  notes R {len(info['right'])} L {len(info['left'])} "
          f"dropped {len(info['right_dropped']) + len(info['left_dropped'])}  segments R {info.get('right_segments')} L {info.get('left_segments')} "
          f"hand-pose err p90 {np.percentile(errs, 90) * 1000 if errs else 0:.1f} mm  finger err p90 {np.percentile(ferr, 90) * 1000 if ferr else 0:.1f} mm")
    if a.out:
        np.savez(a.out, targets=tgt, actions=np.array([P.to_action(g, t) for t in tgt]))
