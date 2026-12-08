"""plan6: whole-phrase arm planning for the RM75 + L20 sim (the Shadow-hand phrase planner idea, shadow-plan/phrase.py).

plan5 holds each hand position and leaves for the next one as late as the speed limit allows (minimum-jerk leg that
ends just before the next onset). Here the arm trajectory of the whole clip is one bounded least-squares per joint:
  * at every onset of a segment (and while its notes start) the arm must be within TOL of the segment's IK pose,
  * between onsets it only has to be near the pose (weight W_POSE) and smooth (2nd differences, weight W_SMOOTH),
so the arm starts moving as soon as the last note of a position has started and glides continuously; then the
per-step speed limit is applied in the plan (what gets executed). Fingers / presses as plan5 (HOLD, CONT).
usage: source diag/env.sh; "$PY" piano-runner/code/rm75-plan6/plan6.py --clip 470
"""
import argparse, json, math, os, sys
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rm75-plan2")); sys.path.insert(0, os.path.join(HERE, "..", "rm75-plan5"))
import plan2 as Q
import plan5 as F
import plan as P
import rm75_env as E

env = lambda k, d: float(os.environ.get("P6_" + k, d))
TOL = env("TOL", 0.01)          # rad: arm joints within this of the segment pose at its onsets
W_SMOOTH = env("W_SMOOTH", 1.0)
W_POSE = env("W_POSE", 0.05)     # pull towards the pose of the segment that is current or next
PRE = int(env("PRE", 1))         # steps before an onset the box applies
Planner6 = F.Planner5
ARM = F.ARM


def arm_phrase(pl, segs, T, home_q, settle):
    """(T, 7) arm targets, moving flags, number of onsets the speed limit makes late"""
    lo, hi = np.full((T, 7), -np.inf), np.full((T, 7), np.inf)
    lo[:settle + 1] = hi[:settle + 1] = home_q
    pose = np.tile(home_q, (T, 1)); has = np.zeros(T, bool)
    for i, s in enumerate(segs):
        nxt_t0 = segs[i + 1]["t0"] if i + 1 < len(segs) else T
        a0 = segs[i - 1]["last_on"] + 1 if i else settle + 1
        pose[a0:min(nxt_t0, T)] = s["q"]; has[a0:min(nxt_t0, T)] = True
        for n in s["notes"]:
            for t in range(max(settle + 1, n["t0"] - PRE), min(n["t0"] + 1, T)):
                lo[t] = np.maximum(lo[t], s["q"] - TOL); hi[t] = np.minimum(hi[t], s["q"] + TOL)
    bad = lo > hi
    lo[bad] = hi[bad] = (lo[bad] + hi[bad]) / 2
    D2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(T - 2, T)) * W_SMOOTH
    Wp = sparse.diags(np.where(has, W_POSE, 1e-6))
    A = sparse.vstack([D2, Wp]).tocsr()
    arm = np.zeros((T, 7))
    for j in range(7):
        b = np.r_[np.zeros(T - 2), Wp @ pose[:, j]]
        l, h = np.maximum(lo[:, j], pl.lo[ARM[j]]), np.minimum(hi[:, j], pl.hi[ARM[j]])
        h = np.maximum(h, l + 1e-9)
        arm[:, j] = lsq_linear(A, b, bounds=(l, h), lsmr_tol="auto", max_iter=5000).x
    # speed limit in the plan: count onsets that end up off their pose
    out = arm.copy(); prev = home_q.copy()
    for t in range(T):
        prev = prev + np.clip(arm[t] - prev, -E.GymEnv.ARM_STEP, E.GymEnv.ARM_STEP); out[t] = prev
    late = sum(1 for s in segs for n in s["notes"] if n["t0"] < T and np.abs(out[n["t0"]] - s["q"]).max() > 3 * TOL)
    moving = np.r_[False, np.abs(np.diff(out, axis=0)).max(1) > 1e-3]
    return out, moving, late


def build(pl):
    """plan5 _build2 (CONT + HOLD) with the arm timing replaced by arm_phrase."""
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
        q_prev = pl.home[ao:ao + 7]
        for s in segs:
            s["q"], poses, s["ik_err"] = pl.seg_ik(side, s["fk"], q_prev)
            s["pose"] = {f: (w, p, s["ik_err"], w) for f, (w, p) in poses.items()}
            trg = {f: np.array([pl.press_x[k], pl.key_y[k], pl.key_top[k] + Q.WAIT + Q.LIFT]) for f, k in s["fk"].items()}
            s["q_up"], _ = pl.hand_ik(side, {f: v - np.array([Q.NEUTRAL_BACK, 0, 0]) for f, v in trg.items()}, s["q"])
            q_prev = s["q"]
            for n in s["notes"]:
                n["ik_err"] = s["ik_err"]
        arm, moving, infeasible = arm_phrase(pl, segs, T, pl.home[ao:ao + 7], settle)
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
            if False:
                _write_presses(tgt, ho, presses, hs); presses = []
        if True:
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



def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int, default=470); ap.add_argument("--out")
    ap.add_argument("--kp", default="1,30")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "diag"))
    c = json.load(open(os.path.join(os.path.dirname(E.__file__), "out", "clips.json")))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0); pl = Planner6(g)
    tgt, info = build(pl)
    res = dict(clip=a.clip, nps=c.get("notes_per_s"), late=info.get("right_infeasible_moves", 0) + info.get("left_infeasible_moves", 0))
    import diagnose as D
    for kp in a.kp.split(","):
        D.KP_SCALE = float(kp); L = D.run(g, pl, tgt, "real"); on, want = L["on"], L["want"]
        tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
        res[f"x{kp}"] = dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn)
    print(json.dumps(res), flush=True)
    if a.out:
        np.savez(a.out, targets=tgt)


if __name__ == "__main__":
    main()
