"""Gate 2: can a policy that does not play get a high reward?

Runs degenerate policies on the same random segments and reports, per policy, the mean per-step value of
every reward term, the total, and frame precision / recall / F1 (pressed keys vs score). A sound reward
gives all of them clearly less than a policy that plays well can reach.

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/probe_reward.py \
           [episodes] [weights-json] [out.json]
"""
import json, sys
import numpy as np
import seg_env as E


def policies(space, rng):
    lo, hi = space.low, space.high
    state = {"a": np.zeros(space.shape)}
    def smooth(_):
        state["a"] = 0.9 * state["a"] + 0.1 * rng.uniform(lo, hi); return state["a"].astype(np.float32)
    return {
        "zero (keep still)": lambda o: np.zeros(space.shape, np.float32),
        "random": lambda o: rng.uniform(lo, hi).astype(np.float32),
        "slow random": smooth,
        "all +1": lambda o: hi.astype(np.float32),
        "all -1": lambda o: lo.astype(np.float32),
    }


def run(episodes=30, weights=None):
    segs = json.load(open("controller-baseline/out/segments.json"))["train_segments"]
    out = {}
    env = E.make_seg_env(segs, seed=0, weights=weights)
    rng = np.random.default_rng(0)
    for name, pol in policies(env.action_space, rng).items():
        terms, tot, tp, fp, fn = {}, [], 0, 0, 0
        env.reset(seed=123)  # same segment sequence for every policy
        for ep in range(episodes):
            obs, _ = env.reset() if ep else (None, None)
            if obs is None:
                obs = np.zeros(env.observation_space.shape, np.float32)
            task = E.inner_task(env); done = False
            while not done:
                want = task._goal_state[0][:-1] > 0.5
                obs, r, te, tr, _ = env.step(pol(obs)); done = te or tr
                on = np.asarray(task.piano.activation, bool)
                tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
                tot.append(r)
                for k, v in task.reward_fn.reward_terms.items():
                    terms.setdefault(k, []).append(float(v))
        p = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        out[name] = dict(total=round(float(np.mean(tot)), 3), f1=round(2 * p * rc / max(p + rc, 1e-9), 3),
                         precision=round(p, 3), recall=round(rc, 3),
                         terms={k: round(float(np.mean(v)), 3) for k, v in terms.items()})
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":
    eps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    w = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
    res = dict(weights={**E.DEFAULT_WEIGHTS, **(w or {})}, episodes=eps, results=run(eps, w))
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(json.dumps(res, indent=1, ensure_ascii=False))
