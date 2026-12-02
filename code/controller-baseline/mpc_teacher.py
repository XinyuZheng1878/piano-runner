"""Non-RL teacher: at every control step, try K short action sequences in the simulator itself (save state,
roll out H steps, restore), execute the first action of the best one. Optionally guided by a specialist policy
(its own rollout is one candidate, and noise is sampled around the better of it and the previous plan).

Writes demos in the same format as collect_demos.py (obs, clean action label, episode id, clip, F1), so
train_bc.py can distil them. Episodes alternate clean / noisy execution (DART): the label is always the
planner's choice for the state actually reached.

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/mpc_teacher.py \
           --clips controller-baseline/out/clips.json --clip 137 --out demos/mpc_137.npz \
           [--model sp2_137.zip] [--K 32] [--H 8] [--episodes 1] [--noise 0.2]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import seg_env as E
from sim_snapshot import Snapshotter

WEIGHTS = {"wrong_penalty": 0.0, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0}  # v0, as the specialists


def counts(task, want):
    on = np.asarray(task.piano.activation, bool)
    return int((on & want).sum()), int((on & ~want).sum()), int((~on & want).sum())


class Planner:
    def __init__(self, env, model=None, K=32, H=8, sigmas=(0.05, 0.15, 0.4), knots=3, bonus=1.0, seed=0):
        self.env, self.model, self.K, self.H = env, model, K, H
        self.sigmas, self.knots, self.bonus = sigmas, knots, bonus
        self.rng = np.random.default_rng(seed)
        self.adim = env.action_space.shape[0]
        self.plan = None; self.snap = Snapshotter(env)

    def reset(self):
        self.plan = np.zeros((self.H, self.adim), np.float32); self.snap = Snapshotter(self.env)

    def _noise(self, sigma):  # smooth in time: random values at a few knots, linearly interpolated
        k = self.rng.standard_normal((self.knots, self.adim)) * sigma
        x = np.linspace(0, self.knots - 1, self.H)
        i = np.minimum(x.astype(int), self.knots - 2); f = (x - i)[:, None]
        return (1 - f) * k[i] + f * k[i + 1]

    def _rollout(self, obs, seq=None):
        """From the saved state: play seq (or the policy if seq is None). Returns score, actions played."""
        task = E.inner_task(self.env); score = 0.0; played = []
        for h in range(self.H):
            if seq is None:
                a = self.model.predict(obs, deterministic=True)[0]
            else:
                a = seq[h]
            a = np.clip(a, -1, 1).astype(np.float32); played.append(a)
            want = task._goal_state[0][:-1] > 0.5
            obs, r, te, tr, _ = self.env.step(a)
            tp, fp, fn = counts(task, want)
            score += r + self.bonus * (tp - fp - fn)
            if te or tr:
                played += [a] * (self.H - len(played)); break
        return score, np.array(played)

    def act(self, obs):
        s0 = self.snap.save(); best = (-np.inf, None)
        anchors = [self.plan]
        if self.model is not None:
            sc, seq = self._rollout(obs); self.snap.restore(s0); best = max(best, (sc, seq), key=lambda x: x[0])
            anchors.append(seq)
        sc, seq = self._rollout(obs, self.plan); self.snap.restore(s0); best = max(best, (sc, seq), key=lambda x: x[0])
        for k in range(self.K - len(anchors)):
            base = best[1] if k % 2 == 0 else anchors[k % len(anchors)]
            cand = np.clip(base + self._noise(self.sigmas[k % len(self.sigmas)]), -1, 1)
            sc, seq = self._rollout(obs, cand); self.snap.restore(s0)
            if sc > best[0]:
                best = (sc, seq)
        a = best[1][0]
        self.plan = np.concatenate([best[1][1:], best[1][-1:]], 0)
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--clip", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--model", default=None)
    ap.add_argument("--K", type=int, default=32); ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--bonus", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=1); ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    model = None
    if a.model:
        from stable_baselines3 import SAC
        model = SAC.load(a.model, device="cpu")
    env = E.make_seg_env([c], seed=a.seed, weights=WEIGHTS, finger_ahead=True)
    pl = Planner(env, model, K=a.K, H=a.H, bonus=a.bonus, seed=a.seed)
    rng = np.random.default_rng(a.seed + 1)
    O, A, EP, f1s = [], [], [], []
    for ep in range(a.episodes):
        t0 = time.time()
        obs, _ = env.reset(); pl.reset(); task = E.inner_task(env); done = False; tp = fp = fn = 0
        sigma = 0.0 if ep % 2 == 0 else a.noise
        pol = dict(tp=0, fp=0, fn=0)
        while not done:
            want = task._goal_state[0][:-1] > 0.5
            act = pl.act(obs)
            O.append(obs.copy()); A.append(act.copy()); EP.append(ep)
            run = np.clip(act + sigma * rng.standard_normal(act.shape), -1, 1).astype(np.float32)
            obs, r, te, tr, _ = env.step(run); done = te or tr
            x, y, z = counts(task, want); tp += x; fp += y; fn += z
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * rc / max(p + rc, 1e-9); f1s.append((sigma, f1))
        print(json.dumps(dict(ep=ep, sigma=sigma, f1=round(f1, 4), tp=tp, fp=fp, fn=fn,
                              minutes=round((time.time() - t0) / 60, 2))), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    clean = [f for s, f in f1s if s == 0.0]; noisy = [f for s, f in f1s if s > 0]
    np.savez_compressed(a.out, obs=np.array(O, np.float32), act=np.array(A, np.float32), ep=np.array(EP, np.int32),
                        clip=a.clip, f1_clean=np.mean(clean), f1_noisy=np.mean(noisy) if noisy else np.nan)


if __name__ == "__main__":
    main()
