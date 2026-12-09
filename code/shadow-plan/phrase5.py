"""phrase5: phrase3 + whole-clip hand/finger assignment by beam search (Shadow hands, OmniPiano sim).

Every note PIG plays is kept; only which hand and finger plays it may change.
Events = distinct onset times. A beam state holds the (hand, finger) of every note sounding now, each hand's
rail position and when it was set, and the last release of each finger. At each event the new notes get
(hand, finger) options: PIG's plus the loc_alt fingers whose rail centre (key_y - finger offset) is closest
to that hand's current rail. Cost of a step:
  w_pig     per note not on PIG's finger (+ w_hand if on the other hand)
  w_inf     per hand whose simultaneous notes fail the IK check (one IK solve, rail free; tips on the keys)
  w_late    per 50 ms the rail needs (4 + d/57 mm steps) beyond the time since that hand's last move
  w_dist    per cm of rail travel
  w_rep     same finger re-pressing a different key < rep_gap after its release
  w_cross   right hand's thumb left of the left hand's thumb (+2 cm)
IK checks are cached per (hand, {(key, finger)}); sets with centre spread < 3 cm pass without IK, > 12 cm fail.
"""
import numpy as np
from phrase import PhrasePlanner
from phrase3 import Phrase3, DEFAULT as P3_DEFAULT
from ik_nominal import IKNominal, SITE_MESH, IDLE_Z

DEFAULT = dict(P3_DEFAULT, wh=True, beam=48, loc_alt=3, loc_tol=0.005, w_pig=0.3, w_hand=1.0, w_inf=6.0,
               w_late=1.0, w_dist=0.05, w_rep=1.0, rep_gap=0.1, w_cross=20.0, sp_lo=0.03, sp_hi=0.12, wh_rail=False, wh_tol=0.012)


def rail_steps(d):
    return 4 + d / 0.057


class _WholeRefinger(IKNominal):
    def reset(self, gym_env):
        super().reset(gym_env)
        cfg = self.cfg
        self.wh_info = {}
        if not cfg.get("wh"):
            return
        ph, H, dt = self.ph, self.hands, self.dt
        jtx = [h.jnames.index("forearm_tx") for h in H]
        off = [PhrasePlanner._calibrate(self, h, j) for h, j in zip(H, jtx)]
        saved = [(h.q, h.q_prev) for h in H]
        notes = sorted([(a, b, k, g // 5, g % 5) for g in range(10) for k, a, b in self.segs[g]])
        N = len(notes)
        ky = [self.keyinfo[n[2]]["xy"][1] for n in notes]
        cen = lambda i, s, f: ky[i] - off[s][f]
        cache = {}

        def check(s, items):  # items: tuple of (note idx, finger) -> (feasible, rail)
            cs = [cen(i, s, f) for i, f in items]
            if len(items) == 1 or max(cs) - min(cs) < cfg["sp_lo"]:
                return True, float(np.mean(cs))
            if max(cs) - min(cs) > cfg["sp_hi"]:
                return False, float(np.mean(cs))
            key = (s, tuple(sorted((notes[i][2], f) for i, f in items)))
            if key in cache:
                return cache[key]
            h = H[s]; h.q = ph.data.qpos[h.qadr].copy(); h.q[jtx[s]] = np.mean(cs); h.q_prev = None
            tg = [("zmin", IDLE_Z, 0.5)] * 5; pts = {}
            for i, f in items:
                ki = self.keyinfo[notes[i][2]]
                pts[f] = (np.array([*ki["xy"], ki["top"] - ki["travel"] - cfg["press_extra"] + SITE_MESH]), cfg["x_black"] if ki["black"] else cfg["x_white"])
                tg[f] = ("pt", pts[f][0], 1.0)
            h.solve(tg, iters=200)
            ok = all(abs(h.ik_xy[f][1] - p[1]) < cfg["loc_tol"] and abs(h.ik_xy[f][0] - p[0]) < xl for f, (p, xl) in pts.items())
            cache[key] = (ok, float(h.q[jtx[s]]) if ok else float(np.mean(cs)))
            return cache[key]

        events = sorted({n[0] for n in notes})
        by_on = {}
        for i, n in enumerate(notes):
            by_on.setdefault(n[0], []).append(i)
        # state: (cost, assign dict idx->(s,f) for sounding notes, rail [r0,r1], tset [t0,t1], lastrel {(s,f):(t,key)}, back)
        r0 = [float(np.mean([cen(i, s, notes[i][4]) for i in range(N) if notes[i][3] == s] or [0.0])) for s in (0, 1)]
        beam = [(0.0, {}, r0, [-1.0, -1.0], {}, None)]
        hist = []
        stats = dict(pig_inf=0, inf=0, changed=0, hand_changed=0)
        # PIG infeasible count (reference)
        for t in events:
            for s in (0, 1):
                it = tuple({notes[i][4]: (i, notes[i][4]) for i in range(N) if notes[i][3] == s and notes[i][0] <= t < notes[i][1]}.values())
                if len(it) > 1 and not check(s, it)[0]:
                    stats["pig_inf"] += 1
        for t in events:
            new = by_on[t]
            opts = []
            for i in new:
                pig = (notes[i][3], notes[i][4]); o = [pig]
                for s in (0, 1):
                    rs = [st[2][s] for st in beam[:1]][0]
                    alts = sorted(range(5), key=lambda f: abs(cen(i, s, f) - rs))
                    o += [(s, f) for f in alts[:cfg["loc_alt"]] if (s, f) != pig]
                opts.append(o)
            nb = {}
            for st in beam:
                cost0, asg, rail, tset, lastrel, _ = st
                held = {i: sf for i, sf in asg.items() if notes[i][1] > t}
                # released notes -> lastrel
                rel = dict(lastrel)
                for i, sf in asg.items():
                    if notes[i][1] <= t:
                        rel[sf] = (notes[i][1], notes[i][2])
                used = set(held.values())

                def rec(j, cur, c):
                    if j == len(new):
                        yield dict(cur), c
                        return
                    i = new[j]
                    for sf in opts[j]:
                        pig_of = lambda m: (notes[m][3], notes[m][4])
                        clash = [m for m, v in list(held.items()) + list(cur.items()) if v == sf]
                        # a finger plays one note at a time; only PIG's own overlaps (both notes on their PIG finger) pass
                        if clash and not (sf == pig_of(i) and all(pig_of(m) == sf for m in clash)):
                            continue
                        cc = c
                        if sf != (notes[i][3], notes[i][4]):
                            cc += cfg["w_pig"] + (cfg["w_hand"] if sf[0] != notes[i][3] else 0.0)
                        if sf in rel and rel[sf][1] != notes[i][2] and t - rel[sf][0] < cfg["rep_gap"]:
                            cc += cfg["w_rep"]
                        cur[i] = sf
                        yield from rec(j + 1, cur, cc)
                        del cur[i]
                for add, c in rec(0, {}, cost0):
                    a2 = dict(held); a2.update(add)
                    rail2, tset2 = list(rail), list(tset); bad = 0
                    for s in (0, 1):
                        it = tuple({f: (i, f) for i, (s_, f) in sorted(a2.items()) if s_ == s}.values())
                        if not it:
                            continue
                        ok, r = check(s, it)
                        if not ok:
                            c += cfg["w_inf"]; bad += 1
                        if any(a2[i][0] == s for i in add):
                            d = abs(r - rail[s])
                            avail = (t - tset[s]) / dt if tset[s] >= 0 else 99
                            c += cfg["w_late"] * max(0.0, rail_steps(d) - avail) * (d > 0.003) + cfg["w_dist"] * d * 100
                            rail2[s] = r; tset2[s] = t
                    if any(v[0] == 0 for v in a2.values()) and any(v[0] == 1 for v in a2.values()):
                        if rail2[0] + off[0][0] < rail2[1] + off[1][0] + 0.02:
                            c += cfg["w_cross"]
                    key = (tuple(sorted(a2.items())), round(rail2[0], 2), round(rail2[1], 2))
                    if key not in nb or nb[key][0] > c:
                        has = [any(v[0] == s_ for v in a2.values()) for s_ in (0, 1)]
                        nb[key] = (c, a2, rail2, tset2, rel, (st, add, bad, t, [rail2[s_] if has[s_] else None for s_ in (0, 1)]))
            beam = sorted(nb.values(), key=lambda x: x[0])[:cfg["beam"]]
        # backtrack
        best = beam[0]; final = {}; st = best
        self.wh_rails = []  # (event time, [rail of hand 0 or None, rail of hand 1 or None]) along the chosen path
        while st[5] is not None:
            prev, add, bad, t_ev, rails = st[5]; final.update(add); stats["inf"] += bad; st = prev
            self.wh_rails.append((t_ev, rails))
        self.wh_rails.reverse()
        for i, (s, f) in final.items():
            if (s, f) != (notes[i][3], notes[i][4]):
                stats["changed"] += 1; stats["hand_changed"] += s != notes[i][3]
        assert len(final) == N
        for g in range(10):
            self.segs[g] = sorted(((notes[i][2], notes[i][0], notes[i][1]) for i, sf in final.items() if sf == (g // 5, g % 5)), key=lambda x: (x[1], x[2]))
        stats["cost"] = round(best[0], 2); stats["ik_cache"] = len(cache)
        self.wh_info = stats
        for h, (q, qp) in zip(H, saved):
            h.q, h.q_prev = q, qp


class Phrase5(Phrase3, _WholeRefinger):
    """wh_rail: the rail plan follows the hand positions the search chose (IK rail of each simultaneous set,
    +- wh_tol, from prep before the event until the next event) instead of phrase.py's per-note windows."""
    def __init__(self, **cfg):
        self.cfg = dict(DEFAULT, **cfg)

    def reset(self, gym_env):
        super().reset(gym_env)
        cfg = self.cfg
        if not cfg.get("wh") or not cfg.get("wh_rail") or not getattr(self, "wh_rails", None):
            return
        from scipy import sparse
        from scipy.optimize import lsq_linear
        dt = self.dt; T = len(self.plan[0]); ph = self.ph
        ev = self.wh_rails + [(1e9, [None, None])]
        for side, h in enumerate(self.hands):
            jtx = h.jnames.index("forearm_tx"); tx0 = float(ph.data.qpos[h.qadr[jtx]])
            lo, hi = np.full(T, h.lo[jtx]), np.full(T, h.hi[jtx]); cen = np.full(T, np.nan)
            for (t, rails), (t2, _) in zip(ev[:-1], ev[1:]):
                r = rails[side]
                if r is None:
                    continue
                a = max(0, int(np.floor((t - cfg["prep"]) / dt))); b = min(T, int(np.ceil(t2 / dt)))
                lo[a:b] = np.maximum(lo[a:b], r - cfg["wh_tol"]) if False else r - cfg["wh_tol"]
                hi[a:b] = r + cfg["wh_tol"]; cen[a:b] = r
            has = ~np.isnan(cen)
            D2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(T - 2, T)) * cfg["w_smooth"]
            Wc = sparse.diags(np.where(has, cfg["w_centre"], 1e-6))
            c0 = np.where(has, cen, tx0)
            A = sparse.vstack([D2, Wc, sparse.csr_matrix(([1e2], ([0], [0])), shape=(1, T))]).tocsr()
            bvec = np.r_[np.zeros(T - 2), Wc @ c0, [1e2 * tx0]]
            lo[0], hi[0] = min(lo[0], tx0), max(hi[0], tx0)
            self.plan[side] = lsq_linear(A, bvec, bounds=(lo, hi + 1e-9), lsmr_tol="auto", max_iter=2000).x
