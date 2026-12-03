"""Record a SAC specialist playing its clip, in the FB views (obs / ach / score), for the FB-CPR discriminator.

usage: python fb/record_expert.py --model <run>/ckpt.zip --clips out/clips.json --clip 470 --out experts/470.npz \
           [--episodes 10] [--noise 0.1]
Episodes alternate clean / noisy execution. Saved per step: obs, act, score, next_obs, next_score, ach (keys after the step), ep; and F1 per episode.
"""
import argparse, json
from pathlib import Path
import numpy as np
import seg_env as E
from fb.piano_env import FBView, WEIGHTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--clips", required=True)
    ap.add_argument("--clip", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=10); ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from stable_baselines3 import SAC
    c = json.load(open(a.clips))["clips"][a.clip]
    model = SAC.load(a.model, device="cpu")
    env = E.make_seg_env([c], seed=a.seed, weights=WEIGHTS, finger_ahead=True)
    view = FBView(env); rng = np.random.default_rng(a.seed)
    O, NO, ACH, EP, F1, ACT, SC, NSC = [], [], [], [], [], [], [], []
    for ep in range(a.episodes):
        full, _ = env.reset(); view.reset_view(); o, _, s = view(full)
        sigma = 0.0 if ep % 2 == 0 else a.noise; done = False; tp = fp = fn = 0
        while not done:
            want = s[0] > 0.5
            act = model.predict(full, deterministic=True)[0]
            act = np.clip(act + sigma * rng.standard_normal(act.shape), -1, 1).astype(np.float32)
            ACT.append(act); SC.append(s.astype(np.uint8))
            full, r, te, tr, _ = env.step(act); done = te or tr
            o2, ach, s = view(full)
            O.append(o); NO.append(o2); ACH.append(ach); NSC.append(s.astype(np.uint8)); EP.append(ep); o = o2
            on = ach > 0.5; tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1); F1.append(2 * p * rc / max(p + rc, 1e-9))
        print(json.dumps(dict(clip=a.clip, ep=ep, sigma=sigma, f1=round(F1[-1], 4))), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, obs=np.array(O, np.float32), next_obs=np.array(NO, np.float32),
                        ach=np.array(ACH, np.uint8), act=np.array(ACT, np.float32), score=np.array(SC, np.uint8), next_score=np.array(NSC, np.uint8), ep=np.array(EP, np.int32), f1=np.array(F1), clip=a.clip)


if __name__ == "__main__":
    main()
