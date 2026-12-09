"""plan8: plan7-best + targeted fixes for where plan7 still loses key-frames (RM75 + L20 sim, research only).

Switches (module globals, env defaults; eval8.py sets them per variant):
  P8_CUT=1        a note held while the arm moves is released as soon as its fingertip would be dragged more than
                  P8_CUT_DY (m) off the key centre (FK of the commanded arm + hand), instead of being dragged across keys.
  P8_LAG=<f:n,..> per-finger press lag: the finger reaches its press pose n steps after the onset (plan7: 1 for all).
  P8_PROFILE=minjerk|trap   arm move profile; trap = trapezoid at P8_VFRAC of the arm speed limit with 1-step ramps
                  (min-jerk averages ~53% of the limit), and the move durations used by the planner follow it.
Everything else is plan7 with THUMB=1, ASSIGN=phrase, MOVE=liftfit, PRESS_LAG=1, WAIT_ARRIVE=1.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rm75-plan7"))
import plan7 as S
from plan7 import Q, E, CH5, fingers, assign_phrase, LIFT_SIGN

_MJ = S.move_steps
S.THUMB, S.ASSIGN, S.MOVE, S.PRESS_LAG, S.WAIT_ARRIVE = 1, "phrase", "liftfit", 1, 1
CUT = int(os.environ.get("P8_CUT", 0))
CUT_DY = float(os.environ.get("P8_CUT_DY", 0.006))
LAG = {int(a): int(b) for a, b in (x.split(":") for x in os.environ.get("P8_LAG", "0:1,1:1,2:1,3:1,4:1").split(","))}
PROFILE = os.environ.get("P8_PROFILE", "minjerk")
RAMPFIX = int(os.environ.get("P8_RAMPFIX", 0))   # 1: the descent reaches the press pose at t_p (plan7: one step earlier)
REL = None                                         # steps before t1 the release starts (None: plan2 RELEASE_EARLY=1)
ARRIVE_PRESS = int(os.environ.get("P8_ARRIVE_PRESS", 0))  # 1: the descent of a note never starts before its window's planned arm arrival
VFRAC = float(os.environ.get("P8_VFRAC", 0.9))
Planner8 = S.Planner7
P, assign_p2, segments_p2 = S.P, S.assign_p2, S.segments_p2
THUMB, ASSIGN, MOVE, PRESS_LAG, WAIT_ARRIVE, LIFT_FULL = 1, "phrase", "liftfit", 1, 1, S.LIFT_FULL


def _trap_move_steps(d):
    """control steps for a lateral hand move of d metres with the trapezoid profile"""
    return int(math.ceil(max(S.RAD_PER_M * d, 0.02) / (VFRAC * E.GymEnv.ARM_STEP))) + 2


def _trap_w(u, n):
    """trapezoid-velocity progress (0..1) at fraction u of an n-step move; ramps last one step"""
    r = min(0.5, 1.0 / max(n, 2))
    if u < r:
        return u * u / (2 * r * (1 - r))
    if u > 1 - r:
        return 1 - (1 - u) ** 2 / (2 * r * (1 - r))
    return (u - r / 2) / (1 - r)


def build(pl):
    S.move_steps = _trap_move_steps if PROFILE == "trap" else _MJ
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
                if PROFILE == "trap":
                    w = _trap_w(u, cuts[i + 1] - cuts[i])
                else:
                    w = u * u * u * (10 - 15 * u + 6 * u * u)
                arm[t] = (1 - w) * q_list[i] + w * q_list[i + 1]
            moving[int(t_start):int(t_end) + 1] = True

        def steps(qs):
            if PROFILE == "trap":
                return int(sum(math.ceil(np.abs(qs[i + 1] - qs[i]).max() / (VFRAC * E.GymEnv.ARM_STEP)) + 1 for i in range(len(qs) - 1))) + 1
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
            t_p = n["t0"] + LAG.get(f, PRESS_LAG)
            if ARRIVE_PRESS and s.get("arrive") is not None:  # never start the descent before the arm is planned to arrive
                t_p = max(t_p, min(s["arrive"] + lead, n["t1"] - 1))
            a = max(0, t_p - lead); b = max(t_p + 1, n["t1"] - (Q.RELEASE_EARLY if REL is None else REL))
            if ARRIVE_PRESS and s.get("arrive") is not None:
                a = max(a, min(s["arrive"], t_p))
            for t in range(a, min(t_p, len(tgt))):
                u = ((t - a) if RAMPFIX else (t - a + 1)) / max(1, t_p - a)
                tgt[t, c] = hov + u * (prs - hov)
            tgt[t_p:b, c] = prs
            if CUT:  # release a held note once the moving arm would drag its fingertip off the key
                for t in range(t_p, min(b, T)):
                    if not moving[t]:
                        continue
                    tip = pl.tips(side, np.r_[tgt[t, ao:ao + 7], tgt[t, ho:ho + 16]])[f]
                    if abs(tip[1] - pl.key_y[n["key"]]) > CUT_DY:
                        if f == 0:
                            tgt[t:b, c] = tuck
                        else:
                            tgt[t:b, c] = wai
                            tgt[t:b, ho + CH5[f][1]] = Q.IDLE_MCP
                        info[side + "_cut"] = info.get(side + "_cut", 0) + 1
                        break
        info[side + "_segments"] = len(segs)
        info[side + "_moving_steps"] = int(moving.sum())
    return np.clip(tgt, pl.lo, pl.hi), info
