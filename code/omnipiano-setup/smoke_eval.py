"""OmniPiano smoke test: official evaluator on the bundled Twinkle task (no PIG dataset needed).

usage: PYTHONPATH=omnipiano-setup envs/omni/bin/python omnipiano-setup/smoke_eval.py [out_dir]
Runs a zero-action policy and a random policy through omnipiano's evaluate_policy() and writes
eval_summary_<policy>.json. These are interface checks, not results.
"""
import json, sys
from pathlib import Path
import numpy as np
import omnipiano
from omnipiano.integrations.eval_callback import evaluate_policy, write_eval_summary

ENV_ID = "OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0"


class Zero:
    def predict(self, obs, deterministic=True):
        return np.zeros(45, np.float32)


class Random:
    def __init__(self, space): self.space = space
    def predict(self, obs, deterministic=True):
        return self.space.sample()


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name in ("zero", "random"):
        env = omnipiano.make(ENV_ID, mode="eval", seed=100, log_dir=str(out / name))
        env.action_space.seed(0)
        pol = Zero() if name == "zero" else Random(env.action_space)
        try:
            res = evaluate_policy(pol, ENV_ID, env, eval_seed=100, num_episodes=2)
        finally:
            env.close()
        res.update(algorithm=f"{name}-smoke", seed=0, total_env_steps=0, protocol_version="1.0")
        write_eval_summary(res, out / f"eval_summary_{name}.json")
        print(name, "F1", round(res["summary"]["episode_task/f1_mean"], 4))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/omnipiano_smoke")
