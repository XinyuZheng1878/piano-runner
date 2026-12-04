"""Score-driven motion plan for the RM75 + L20 new sim (rm75_env), one clip at a time.

Per hand: choose a finger (index..little) for every note with a dynamic program that keeps the hand still as long as
possible, solve arm IK so that the chosen fingers sit just above their keys, move the arm there early and smoothly
(no return to a ready pose between notes), and press with the finger's knuckle channel. The result is a 20 Hz
sequence of 47 policy actions (same action space as training), scored with the training F1.

Usage: python plan.py --clip 470 [--out plan_470.npz]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repo", "controller-baseline"))
import rm75_env as E

FINGERS = ["thumb", "index", "middle", "ring", "little"]
PLAY = [1, 2, 3, 4]                     # fingers used (thumb tip sits 3.5 cm higher than the others)
KNUCKLE = {1: 1, 2: 2, 3: 3, 4: 4}      # finger -> position of its l20 knuckle channel in the 16 hand channels
SIDE = {"right": (0, 7), "left": (23, 30)}  # arm / hand offsets in the 47-vector
PRESS = float(os.environ.get('PLAN_PRESS', 100))  # knuckle command while pressing (home ~198 = up; 70 curls under and lets go)
WHITE_X, BLACK_X = float(os.environ.get('PLAN_WHITE_X', 0.035)), float(os.environ.get('PLAN_BLACK_X', -0.06))        # press point along the key (front of white keys / middle of black keys)
IDLE_UP = float(os.environ.get('PLAN_IDLE_UP', 0.008))  # idle fingers this much higher than the playing one
REST = float(os.environ.get('PLAN_REST', 198))  # knuckle command of a resting finger (home 198 = straight)
PRESS_LEAD = int(os.environ.get('PLAN_PRESS_LEAD', 1))  # steps before the onset the press starts
CHORD_TOL = float(os.environ.get('PLAN_CHORD_TOL', 0.02))  # max misfit when one hand position covers a chord
SEG_TOL = float(os.environ.get('PLAN_SEG_TOL', 0.008))  # anchors this close share one hand position
HOVER = float(os.environ.get('PLAN_HOVER', 0.004))
REP_GAP = int(os.environ.get('PLAN_REP_GAP', 1))                              # release steps before a repeat by the same finger                          # fingertip height above the key top at rest


class Planner:
    def __init__(self, g):
        self.g, self.task = g, g.task
        g.reset()
        ph = g._env.physics
        self.ph = ph.copy(share_model=True)
        p = self.task.piano
        kg = ph.bind(p._key_geoms)
        self.key_x = kg.xpos[:, 0].copy()  # 0 unless the piano is shifted (RM75_PIANO_SHIFT)
        self.key_y = kg.xpos[:, 1].copy()
        self.key_top = kg.xpos[:, 2] + kg.size[:, 2]
        self.black = np.array([p.is_key_black(k) if callable(getattr(p, "is_key_black", None)) else False
                               for k in range(len(self.key_y))])
        self.hands = {"right": self.task.right_hand, "left": self.task.left_hand}
        self.home = g.home.copy()
        for side in SIDE:  # fingers rest half-curled just above the keys, so a press is a short stroke
            for f in PLAY:
                self.home[SIDE[side][1] + KNUCKLE[f]] = REST
        self._ik_cache = {}

    def tips(self, side, a23):
        hand = self.hands[side]
        self.ph.bind(hand.joints).qpos = hand.targets(a23)
        self.ph.forward()
        return np.array([self.ph.named.data.site_xpos[f"{side}_rm75_l20/{side}_{f}_tip"] for f in FINGERS])

    def ik(self, side, targets, iters=60, idle_z=None):
        """Arm joints (7) placing finger f's tip at targets[f] (xyz); the other fingers' tips at height idle_z."""
        key = (side, idle_z, tuple(sorted((f, tuple(np.round(t, 4))) for f, t in targets.items())))
        if key in self._ik_cache:
            return self._ik_cache[key]
        ao, ho = SIDE[side]
        a = np.r_[self.home[ao:ao + 7], self.home[ho:ho + 16]]
        lo, hi = self.g.lo[ao:ao + 7], self.g.hi[ao:ao + 7]
        fs = sorted(targets)
        idle = [f for f in PLAY if f not in targets] if idle_z is not None else []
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
                h = 1e-4 if a[j] + 1e-4 <= hi[j] else -1e-4  # stay inside the joint limits
                b = a.copy(); b[j] += h
                c = self.tips(side, b)
                J[:, j] = (sel(c) - sel(cur)) / h
            lam, w = 1e-3, 3e-3  # damping, pull toward home posture (keeps the wrist natural)
            dq = np.linalg.solve(J.T @ J + (lam + w) * np.eye(7), J.T @ err + w * (q0 - a[:7]))
            a[:7] = np.clip(a[:7] + np.clip(dq, -0.2, 0.2), lo + 1e-4, hi - 1e-4)
        self._ik_cache[key] = a[:7].copy()
        return a[:7].copy()

    def rest_tips(self, side):
        ao, ho = SIDE[side]
        return self.tips(side, np.r_[self.home[ao:ao + 7], self.home[ho:ho + 16]])

    def finger_offsets(self, side):
        """Lateral (y) offset of each fingertip from the index tip at home."""
        ao, ho = SIDE[side]
        t = self.tips(side, np.r_[self.home[ao:ao + 7], self.home[ho:ho + 16]])
        return {f: t[f, 1] - t[1, 1] for f in PLAY}


def hand_notes(task, side):
    """[(onset_step, end_step, key, pig_finger)] for one hand, from the task's per-step note lists."""
    want = range(0, 5) if side == "right" else range(5, 10)
    on = {}
    out = []
    for t, ns in enumerate(task._notes):
        cur = {n.key for n in ns if n.fingering in want}
        for n in ns:
            if n.fingering in want and n.key not in on:
                on[n.key] = (t, n.fingering)
        for k in list(on):
            if k not in cur:
                out.append((on[k][0], t, k, on[k][1])); del on[k]
    for k, (t0, f) in on.items():
        out.append((t0, len(task._notes), k, f))
    return sorted(out)


def assign(pl, side, notes):
    """DP over hand anchor (y of the index tip): every note gets a finger; cost = hand travel + stretch."""
    if not notes:
        return []
    off = pl.finger_offsets(side)
    onsets = sorted({n[0] for n in notes})
    groups = [[n for n in notes if n[0] == t] for t in onsets]
    # candidate anchors for a group: each (note, finger) choice implies anchor = key_y - off[f]
    states = []
    for grp in groups:
        cands = {}
        keys = sorted(n[2] for n in grp)
        import itertools
        for fs in itertools.permutations(PLAY, len(keys)) if len(keys) <= 4 else []:
            # fingers must lie across the keys in the same order as the keys (by y), whichever hand
            if len(keys) > 1 and list(np.argsort([off[f] for f in fs])) != list(np.argsort([pl.key_y[k] for k in keys])):
                continue
            anchors = [pl.key_y[k] - off[f] for k, f in zip(keys, fs)]
            spread = max(anchors) - min(anchors)
            if spread > CHORD_TOL:
                continue
            cands[fs] = (float(np.mean(anchors)), spread)
        if not cands:  # too wide for one hand: give up on the extra notes (keep lowest/highest by finger order)
            fs = tuple(PLAY[:1]) * len(keys)
            cands[fs] = (float(pl.key_y[keys[0]] - off[PLAY[0]]), 0.0)
        states.append((keys, cands))
    # Viterbi
    prev = {fs: (s * 5, None) for fs, (anc, s) in states[0][1].items()}
    hist = [prev]
    for i in range(1, len(states)):
        cur = {}
        for fs, (anc, s) in states[i][1].items():
            best = None
            for pfs, (pc, _) in hist[-1].items():
                panc = states[i - 1][1][pfs][0]
                c = pc + abs(anc - panc) + 5 * s
                if best is None or c < best[0]:
                    best = (c, pfs)
            cur[fs] = best
        hist.append(cur)
    fs = min(hist[-1], key=lambda k: hist[-1][k][0])
    choice = [None] * len(states)
    for i in range(len(states) - 1, -1, -1):
        choice[i] = fs
        fs = hist[i][fs][1]
    plan = []
    for (keys, cands), fs, grp in zip(states, choice, groups):
        anc = cands[fs][0]
        fmap = dict(zip(keys, fs))
        for n in grp:
            plan.append(dict(t0=n[0], t1=n[1], key=n[2], finger=fmap[n[2]], anchor=anc))
    return plan


def build(pl, lead_steps=int(os.environ.get('PLAN_LEAD', 3)), smooth=0.5):
    T = len(pl.task._notes)
    tgt = np.tile(pl.home, (T, 1))  # absolute targets (joint angles / channel commands)
    info = {}
    for side in ("right", "left"):
        ao, ho = SIDE[side]
        notes = assign(pl, side, hand_notes(pl.task, side))
        info[side] = notes
        if not notes:
            continue
        # segments: consecutive notes playable from one hand position (same anchor, each finger on one key);
        # the arm stays still within a segment and glides (minimum-jerk) to the next one between them
        segs = []
        for n in sorted(notes, key=lambda n: n["t0"]):
            cur = segs[-1] if segs else None
            if cur and abs(n["anchor"] - cur["anchor"]) < SEG_TOL and cur["fk"].get(n["finger"], n["key"]) == n["key"]:
                cur["fk"][n["finger"]] = n["key"]; cur["t1"] = max(cur["t1"], n["t1"]); cur["last_on"] = n["t0"]
            else:
                segs.append(dict(anchor=n["anchor"], fk={n["finger"]: n["key"]}, t0=n["t0"], t1=n["t1"], last_on=n["t0"]))
        for sg in segs:
            trg = {f: np.array([pl.key_x[k] + (BLACK_X if pl.black[k] else WHITE_X), pl.key_y[k], pl.key_top[k] + HOVER])
                   for f, k in sg["fk"].items()}
            sg["q"] = pl.ik(side, trg, idle_z=0.0225 + HOVER + IDLE_UP)
        arm = np.zeros((T, 7)); arm[:] = segs[0]["q"]
        for i in range(1, len(segs)):
            prev, nxt = segs[i - 1], segs[i]
            end = max(nxt["t0"] - 1, prev["last_on"] + 1)        # arrive one step before the first press
            # leave once the previous notes are released (a held note must not be dragged), but early enough to arrive
            start = min(max(prev["last_on"] + 1, min(prev["t1"] - 1, end - 2), end - lead_steps - 2), end - 1)
            for t in range(start, T):
                u = min(1.0, (t - start + 1) / max(1, end - start))
                w = u * u * u * (10 - 15 * u + 6 * u * u)             # minimum-jerk profile
                arm[t] = (1 - w) * prev["q"] + w * nxt["q"]
        info[side + "_segments"] = len(segs)
        tgt[:, ao:ao + 7] = arm
        # fingers: press from one step before the onset (finger travel) to one step before the end (release)
        nxt_on = {}
        for n in notes: nxt_on.setdefault(n["finger"], []).append(n["t0"])
        for n in notes:
            ch = ho + KNUCKLE[n["finger"]]
            # the same finger playing again right after: lift earlier so the key comes back up
            gap = REP_GAP if any(n["t1"] <= t0 <= n["t1"] + PRESS_LEAD for t0 in nxt_on[n["finger"]]) else 1
            a, b = max(0, n["t0"] - PRESS_LEAD), max(n["t0"] + 1, n["t1"] - gap)
            tgt[a:b, ch] = PRESS
    return tgt, info


def to_action(g, t):
    a = np.where(t >= g.home, (t - g.home) / np.maximum(g.hi - g.home, 1e-9), (t - g.home) / np.maximum(g.home - g.lo, 1e-9))
    a[-1] = -1.0
    return np.clip(a, -1, 1)


def score(g, tgt):
    task = g.task
    g.reset()
    tp = fp = fn = 0
    while True:
        t = min(task._t_idx, len(tgt) - 1)  # tgt is indexed like task._notes (reset already used the settle steps)
        want = task._goal_state[0][:-1] > 0.5
        _, _, te, tr, _ = g.step(to_action(g, tgt[t]))
        on = np.asarray(task.piano.activation, bool)
        tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
        if te or tr:
            break
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return round(2 * p * r / max(p + r, 1e-9), 4), tp, fp, fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=470)
    ap.add_argument("--clips", default="repo/controller-baseline/out/clips.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0)
    pl = Planner(g)
    tgt, info = build(pl)
    f1, tp, fp, fn = score(g, tgt)
    print(f"clip {a.clip}: F1 {f1}  tp {tp} fp {fp} fn {fn}  notes R {len(info['right'])} L {len(info['left'])}  hand positions R {info.get('right_segments')} L {info.get('left_segments')}")
    if a.out:
        np.savez(a.out, targets=tgt, actions=np.array([to_action(g, t) for t in tgt]))
