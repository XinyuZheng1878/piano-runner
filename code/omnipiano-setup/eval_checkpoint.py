"""Official OmniPiano evaluation of a Stable-Baselines3 SAC checkpoint.

usage: MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup envs/omni/bin/python omnipiano-setup/eval_checkpoint.py \
           <model.zip> [env_id] [episodes]
Prints the mean frame-level F1 / precision / recall from omnipiano's evaluate_policy (eval seed 100).
"""
import sys
import omnipiano
from stable_baselines3 import SAC
from omnipiano.integrations.eval_callback import evaluate_policy
import local_tasks


def main(path, env_id="OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0", episodes=5):
    local_tasks.register_all()
    model = SAC.load(path, device="cpu")

    class Policy:
        def predict(self, obs, deterministic=True): return model.predict(obs, deterministic=True)[0]

    env = omnipiano.make(env_id, mode="eval", seed=100)
    try:
        res = evaluate_policy(Policy(), env_id, env, eval_seed=100, num_episodes=int(episodes))
    finally:
        env.close()
    s = res["summary"]
    print({k: round(v, 3) for k, v in s.items() if isinstance(v, float) and k.endswith("_mean")
           and any(w in k for w in ("f1", "precision", "recall"))})


if __name__ == "__main__":
    main(*sys.argv[1:])
