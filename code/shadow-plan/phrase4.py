"""phrase4: phrase3 + local refingering of over-stretched spans (Shadow hands, OmniPiano sim).

PIG fingering is kept everywhere except at moments where the notes one hand must hold at once cannot all be
reached (IK check). No note is ever dropped; only the finger (or hand) playing it changes.
  - at each onset, S = notes of one hand sounding then; skip if their rail centres (key_y - finger offset)
    spread < loc_spread
  - IK feasibility = one IK solve (rail free, 200 iterations) pressing all of S; every tip within loc_tol sideways
    and within the key's usable length along it (x_white / x_black)
  - if PIG's assignment is infeasible:
    1. permutations of distinct fingers of the same hand for S (each finger free over the note's whole interval),
       ranked by centre spread then by number of changed notes; first IK-feasible one (<= loc_tries checked)
    2. else (loc_cross) the note farthest from the others moves to a free finger of the other hand, if that
       hand can press it together with its own notes sounding at that onset (IK check) and the hands do not
       cross (left-hand centre stays left of the right hand's)
On the 42 clips, PIG's infeasible spans are mostly two notes 15-25 cm apart in one hand: no in-hand
fingering reaches both, so step 1 rarely applies.
"""
import itertools
import numpy as np
from phrase import PhrasePlanner
from phrase3 import Phrase3, DEFAULT as P3_DEFAULT
from ik_nominal import IKNominal, SITE_MESH, IDLE_Z

DEFAULT = dict(P3_DEFAULT, loc=True, loc_spread=0.03, loc_tol=0.005, loc_tries=6, loc_cross=True)


class _LocalRefinger(IKNominal):
    def reset(self, gym_env):
        super().reset(gym_env)
        cfg = self.cfg; self.loc_info = dict(checked=0, infeasible=0, fixed=0, crossed=0, changed_notes=0)
        if not cfg.get("loc"):
            return
        ph = self.ph; H = self.hands
        jtx = [h.jnames.index("forearm_tx") for h in H]
        off = [PhrasePlanner._calibrate(self, h, j) for h, j in zip(H, jtx)]
        saved = [(h.q, h.q_prev) for h in H]
        notes = [dict(s=g // 5, f=g % 5, key=k, t0=a, t1=b) for g in range(10) for k, a, b in self.segs[g]]
        ky = lambda n: self.keyinfo[n["key"]]["xy"][1]
        centre = lambda n, s, f: ky(n) - off[s][f]

        def feasible(s, S, fs):
            h = H[s]; c = np.mean([centre(n, s, f) for n, f in zip(S, fs)])
            h.q = ph.data.qpos[h.qadr].copy(); h.q[jtx[s]] = c; h.q_prev = None
            tg = [("zmin", IDLE_Z, 0.5)] * 5; pts = {}
            for n, f in zip(S, fs):
                ki = self.keyinfo[n["key"]]
                pts[f] = (np.array([*ki["xy"], ki["top"] - ki["travel"] - cfg["press_extra"] + SITE_MESH]),
                          cfg["x_black"] if ki["black"] else cfg["x_white"])
                tg[f] = ("pt", pts[f][0], 1.0)
            h.solve(tg, iters=200)
            return all(abs(h.ik_xy[f][1] - p[1]) < cfg["loc_tol"] and abs(h.ik_xy[f][0] - p[0]) < xl for f, (p, xl) in pts.items())

        def free(n, s, f, skip):
            return all(not (o["s"] == s and o["f"] == f and o["t0"] < n["t1"] and n["t0"] < o["t1"]) for o in notes if id(o) not in skip)

        for t in sorted({n["t0"] for n in notes}):
            for s in (0, 1):
                S = [n for n in notes if n["s"] == s and n["t0"] <= t < n["t1"]]
                if len(S) < 2:
                    continue
                cs = [centre(n, s, n["f"]) for n in S]
                if max(cs) - min(cs) < cfg["loc_spread"]:
                    continue
                self.loc_info["checked"] += 1
                if feasible(s, S, [n["f"] for n in S]):
                    continue
                self.loc_info["infeasible"] += 1
                skip = {id(n) for n in S}
                cands = []
                for fs in itertools.permutations(range(5), len(S)):
                    if all(free(n, s, f, skip) for n, f in zip(S, fs)):
                        c = [centre(n, s, f) for n, f in zip(S, fs)]
                        cands.append((max(c) - min(c), sum(f != n["f"] for n, f in zip(S, fs)), fs))
                cands.sort(); done = False
                for _, nch, fs in cands[:cfg["loc_tries"]]:
                    if nch and feasible(s, S, fs):
                        for n, f in zip(S, fs):
                            n["f"] = f
                        self.loc_info["fixed"] += 1; self.loc_info["changed_notes"] += nch; done = True
                        break
                if done or not cfg["loc_cross"]:
                    continue
                # move the outlier note to the other hand
                med = np.median(cs); n = S[int(np.argmax([abs(c - med) for c in cs]))]
                o = 1 - s
                S2 = [m for m in notes if m["s"] == o and m["t0"] < n["t1"] and n["t0"] < m["t1"]]
                # hands must not cross: right hand (side 0) stays right (larger y) of the left hand
                c_rest = np.mean([c for m, c in zip(S, cs) if m is not n])
                for f in range(5):
                    if not free(n, o, f, set()):
                        continue
                    c_new = centre(n, o, f)
                    if (o == 1 and c_new >= c_rest) or (o == 0 and c_new <= c_rest):
                        continue
                    if feasible(o, S2 + [n], [m["f"] for m in S2] + [f]):
                        n["s"], n["f"] = o, f
                        self.loc_info["crossed"] += 1; self.loc_info["changed_notes"] += 1
                        break
        for g in range(10):
            self.segs[g] = sorted(((n["key"], n["t0"], n["t1"]) for n in notes if n["s"] == g // 5 and n["f"] == g % 5), key=lambda x: (x[1], x[2]))
        for h, (q, qp) in zip(H, saved):
            h.q, h.q_prev = q, qp


class Phrase4(Phrase3, _LocalRefinger):
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)
