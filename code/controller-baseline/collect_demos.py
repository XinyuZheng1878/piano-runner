"""Record a specialist's playing of its clip as (observation, action) pairs for distillation.

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/collect_demos.py \
           --model <run>/ckpt.zip --clips controller-baseline/out/clips.json --clip 29 --out demos/29.npz \
           [--episodes 20] [--noise 0.2]
Episodes alternate between the clean specialist and a perturbed one: with --noise, the executed action gets
Gaussian noise but the recorded label is always the specialist's clean action for the state reached, so the
student also learns how to recover from small mistakes (DART-style). Also writes the clean episode's F1.
"""
import argparse, json
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
import seg_env as E

WEIGHTS = {"wrong_penalty": 0.0, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0}  # v0; reward is not stored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--clips", required=True)
    ap.add_argument("--clip", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    model = SAC.load(a.model, device="cpu")
    env = E.make_seg_env([c], seed=a.seed, weights=WEIGHTS, finger_ahead=True)
    rng = np.random.default_rng(a.seed)
    O, A, EP = [], [], []; f1s = []
    for ep in range(a.episodes):
        obs, _ = env.reset(); task = E.inner_task(env); done = False; tp = fp = fn = 0
        sigma = 0.0 if ep % 2 == 0 else a.noise
        while not done:
            want = task._goal_state[0][:-1] > 0.5
            act = model.predict(obs, deterministic=True)[0]
            O.append(obs.copy()); A.append(act.copy()); EP.append(ep)
            run = np.clip(act + sigma * rng.standard_normal(act.shape), -1, 1).astype(np.float32)
            obs, r, te, tr, _ = env.step(run); done = te or tr
            on = np.asarray(task.piano.activation, bool)
            tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1s.append((sigma, 2 * p * rc / max(p + rc, 1e-9)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    clean = [f for s, f in f1s if s == 0.0]; noisy = [f for s, f in f1s if s > 0]
    np.savez_compressed(a.out, obs=np.array(O, np.float32), act=np.array(A, np.float32), ep=np.array(EP, np.int32),
                        clip=a.clip, f1_clean=np.mean(clean), f1_noisy=np.mean(noisy) if noisy else np.nan)
    print(json.dumps(dict(clip=a.clip, steps=len(O), f1_clean=round(float(np.mean(clean)), 4),
                          f1_noisy=round(float(np.mean(noisy)), 4) if noisy else None)))


if __name__ == "__main__":
    main()
