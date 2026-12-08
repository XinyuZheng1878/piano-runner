"""plan3: the score + fingering plan turned into joint commands with the simulator itself as the planning model.

plan.py gives a nominal trajectory (hand per note from PIG, finger, hand positions, press timing). At every control
step plan3 tries K short corrections of the next H steps of that trajectory *in the simulator* (save state, roll
out, restore) and executes the first step of the best one, so joint speed limits, tracking lag, key reaction forces
and finger-key contact are all part of the planning model instead of being idealised away.

Corrections: arm joints (both arms) and the four playing fingers' channels (knuckle, side swing, distal), smooth in
time (random values at a few knots, interpolated), sampled around the previous best (warm start) and around zero.
Score of a rollout, per step: right keys down - fn - W_FP * wrong keys down, plus small dense terms: depth of the
wanted keys, depth of unwanted keys, fingertip over its next key (lateral / front edge).

usage: source diag/env.sh; "$PY" piano-runner/code/rm75-plan3/plan3.py --clip 470 --out diag/out_p3/clip470.npz
Writes targets (T, 47), indexed like task._notes, that replay to the same result (diagnose.py --planner plan3).
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np

import sim_snapshot as S
S._OK_MODS = S._OK_MODS + ("rm75_env",)
import rm75_env as E
import plan as P

env = lambda k, d: float(os.environ.get("P3_" + k, d))
W_FP = env("W_FP", 1.0)
W_DEPTH = env("W_DEPTH", 0.5)      # per wanted key, x normalized depth
W_BAD_DEPTH = env("W_BAD_DEPTH", 0.5)
W_TIP = env("W_TIP", 100.0)       # per metre of fingertip error over its key (note sounding now or within LOOK steps)
LOOK = int(env("LOOK", 3))
FINGER_CH = [1, 2, 3, 4, 6, 7, 8, 9, 12, 13, 14, 15]  # knuckle, side swing, distal of fingers 1-4 (16 hand channels)


class MPC:
    def __init__(self, g, tgt, info, K=32, H=8, knots=3, sig_arm=0.04, sig_hand=25.0, seed=0, iters=2):
        self.g, self.tgt, self.K, self.H, self.knots, self.iters = g, tgt, K, H, knots, iters
        self.rng = np.random.default_rng(seed)
        self.T = len(tgt)
        self.ch = np.r_[0:7, 23:30, [7 + c for c in FINGER_CH], [30 + c for c in FINGER_CH]]
        self.sig = np.r_[[sig_arm] * 14, [sig_hand] * 24]
        self.notes = [(0 if s == "right" else 1, n["finger"], n["key"], n["t0"], n["t1"]) for s in ("right", "left")
                      for n in info[s]]
        ph = g._env.physics
        self.sites = np.array([[ph.model.name2id(f"{s}_rm75_l20/{s}_{f}_tip", "site") for f in P.FINGERS]
                               for s in ("right", "left")])
        kg = ph.bind(g.task.piano._key_geoms)
        self.key_y = kg.xpos[:, 1].copy(); self.half_w = kg.size[:, 1].copy()
        self.key_front = kg.xpos[:, 0] + kg.size[:, 0]

    def target(self, t, off_row):
        x = self.tgt[min(t, self.T - 1)].copy()
        x[self.ch] += off_row
        return np.clip(x, self.g.lo, self.g.hi)

    def _noise(self, sigma_scale):
        k = self.rng.standard_normal((self.knots, len(self.ch))) * self.sig * sigma_scale
        x = np.linspace(0, self.knots - 1, self.H)
        i = np.minimum(x.astype(int), self.knots - 2); f = (x - i)[:, None]
        return (1 - f) * k[i] + f * k[i + 1]

    def step_score(self, want):
        g, task = self.g, self.g.task
        on = np.asarray(task.piano.activation, bool)
        tp, fp, fn = int((on & want).sum()), int((on & ~want).sum()), int((~on & want).sum())
        depth = np.asarray(task.piano._normalized_state)
        sc = tp - fn - W_FP * fp + W_DEPTH * depth[want].sum() - W_BAD_DEPTH * depth[~want].sum()
        t = task._t_idx
        tips = g._env.physics.data.site_xpos[self.sites]
        err = 0.0
        for s, f, k, t0, t1 in self.notes:
            if t0 - LOOK <= t < t1:
                tip = tips[s, f]
                err += max(0.0, abs(tip[1] - self.key_y[k]) - 0.5 * self.half_w[k]) + max(0.0, tip[0] - (self.key_front[k] - 0.008))
        return sc - W_TIP * err

    def rollout(self, off):
        g, task = self.g, self.g.task; sc = 0.0
        for h in range(self.H):
            want = task._goal_state[0][:-1] > 0.5
            _, _, te, tr, info = g.step(P.to_action(g, self.target(task._t_idx, off[h])))
            if info.get("physics_error"):
                return -1e9
            sc += self.step_score(want)
            if te or tr:
                break
        return sc

    def run(self, log=False):
        g, task = self.g, self.g.task
        g.reset(); snap = S.Snapshotter(g)
        warm = np.zeros((self.H, len(self.ch)))
        executed = {}; tp = fp = fn = 0; n_roll = 0; t_start = time.time()
        while True:
            s0 = snap.save()
            cands = [np.zeros_like(warm), warm]
            best = (-np.inf, None)
            for it in range(self.iters):
                if it:
                    cands = []
                n_new = self.K // self.iters - len(cands)
                for k in range(n_new):
                    base = best[1] if (best[1] is not None and k % 2 == 0) else (warm if k % 4 == 1 else np.zeros_like(warm))
                    scale = (0.3, 1.0, 0.6)[k % 3] * (0.5 if it else 1.0)
                    cands.append(base + self._noise(scale))
                for c in cands:
                    sc = self.rollout(c); snap.restore(s0); n_roll += 1
                    if sc > best[0]:
                        best = (sc, c)
            off = best[1]
            t = task._t_idx
            x = self.target(t, off[0]); executed[t] = x
            want = task._goal_state[0][:-1] > 0.5
            _, _, te, tr, info = g.step(P.to_action(g, x))
            on = np.asarray(task.piano.activation, bool)
            tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
            warm = np.concatenate([off[1:], off[-1:]], 0)
            if log and t % 10 == 0:
                print(t, tp, fp, fn, round(time.time() - t_start, 1), flush=True)
            if te or tr or info.get("physics_error"):
                break
        out = self.tgt.copy()
        for t, x in executed.items():
            if t < len(out):
                out[t] = x
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return out, dict(f1=round(f1, 4), tp=tp, fp=fp, fn=fn, rollouts=n_roll, minutes=round((time.time() - t_start) / 60, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=470)
    ap.add_argument("--clips", default=str(Path(E.__file__).parent / "out" / "clips.json"))
    ap.add_argument("--K", type=int, default=32); ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--sig-arm", type=float, default=0.04); ap.add_argument("--sig-hand", type=float, default=25.0)
    ap.add_argument("--out"); ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0)
    pl = P.Planner(g)
    tgt, info = P.build(pl)
    base = P.score(g, tgt)
    m = MPC(g, tgt, info, K=a.K, H=a.H, sig_arm=a.sig_arm, sig_hand=a.sig_hand, iters=a.iters)
    out, res = m.run(log=a.log)
    rep = P.score(g, out)  # replay check: must equal res["f1"]
    print(json.dumps(dict(clip=a.clip, plan_f1=base[0], plan3=res, replay_f1=rep[0])), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, targets=out, plan_f1=base[0], **{k: v for k, v in res.items()})


if __name__ == "__main__":
    main()
