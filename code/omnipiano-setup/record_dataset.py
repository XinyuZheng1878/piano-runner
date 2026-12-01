"""Record OmniPiano episodes as (camera images, proprioception, key state, goal, action) datasets.

Raw material for learning a latent state from observations and a latent action jointly with it.
Any policy with predict(obs) can drive the hands: random, zero, or a Stable-Baselines3 checkpoint.

usage:
  MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup python omnipiano-setup/record_dataset.py \
      --out data/omni_v1 --env OmniPianoLocal-TwinkleRousseau-TwoHand-GeneralRL-v0 \
      --policy random --episodes 4 [--policy sb3:path/to/model.zip --noise 0.1]

One file per episode: <out>/<env>/<policy>_s<seed>.npz with, per control step t (20 Hz).
State at time t, i.e. BEFORE action t (all aligned with each other):
  img_<camera>   (T, H, W, 3) uint8   camera image
  obs            (T, D) float32       the standard OmniPiano observation the policy sees
  goal_now       (T, 89) float32      keys (+ sustain) the score asks for now (from obs)
  joints         (T, J) float32       hand joint positions (proprioception, from obs)
  tip_pos        (T, 10, 3) float32   fingertip positions, rh then lh, thumb..pinky.
                                      PRIVILEGED simulator state: for probing / supervision only,
                                      never as a policy input.
Action t and its result:
  action         (T, 45) float32      canonical action in [-1, 1]
  reward         (T,) float32         task reward for step t
  key_on         (T, 88) bool         official piano.activation after step t
and a JSON sidecar with env id, policy, seed, cameras, resolution and the episode's official metrics.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import omnipiano
import local_tasks

CAMERAS = ("piano/egocentric", "piano/topdown")


def obs_layout(env):
    """name -> slice of the flat standard observation.

    dm_env_wrappers' ConcatObservationWrapper concatenates the fields in SORTED name order,
    not in declaration order (see its docstring); tests/test_record_dataset.py checks this."""
    e = env
    while type(e).__name__ != "ConcatObservationWrapper":
        e = getattr(e, "env", None) or getattr(e, "_env", None) or getattr(e, "_environment", None)
    spec = e._environment.observation_spec(); out = {}; i = 0
    for n in sorted(e._obs_names):
        size = int(np.prod(spec[n].shape)) if spec[n].shape else 1
        out[n] = slice(i, i + size); i += size
    return out


def inner_dm_env(env):
    e = env
    while True:
        nxt = getattr(e, "env", None) or getattr(e, "_env", None) or getattr(e, "_environment", None)
        if nxt is None: return e
        e = nxt


class RandomPolicy:
    def __init__(self, space, seed): self.space = space; self.space.seed(seed)
    def predict(self, obs, deterministic=True): return self.space.sample()


class ZeroPolicy:
    def __init__(self, dim): self.dim = dim
    def predict(self, obs, deterministic=True): return np.zeros(self.dim, np.float32)


class SB3Policy:
    def __init__(self, path, noise, seed):
        from stable_baselines3 import SAC
        self.model = SAC.load(path, device="cpu"); self.noise = noise; self.rng = np.random.default_rng(seed)
    def predict(self, obs, deterministic=True):
        a = self.model.predict(obs, deterministic=True)[0]
        if self.noise: a = np.clip(a + self.noise * self.rng.standard_normal(a.shape), -1, 1)
        return a


def make_policy(spec, env, seed, noise):
    if spec == "random": return RandomPolicy(env.action_space, seed)
    if spec == "zero": return ZeroPolicy(env.action_space.shape[0])
    if spec.startswith("sb3:"): return SB3Policy(spec[4:], noise, seed)
    raise ValueError(spec)


def record_episode(env_id, policy_spec, seed, out_dir, res, noise=0.0):
    env = omnipiano.make(env_id, mode="eval", seed=seed)
    pol = make_policy(policy_spec, env, seed, noise)
    lay = obs_layout(env)
    jnames = [n for n in lay if n.endswith("joints_pos")]
    obs, info = env.reset(seed=seed)
    buf = {k: [] for k in ["obs", "action", "reward", "key_on", "goal_now", "joints", "tip_pos"] + [f"img_{c.split('/')[-1]}" for c in CAMERAS]}
    done = False; t0 = time.time()
    while not done:
        # --- state at time t (before action t): images, observation, proprioception, fingertips
        dm = inner_dm_env(env)  # re-fetch every step: the gym adapter rebuilds the dm_control env on reset
        ph, task = dm.physics, dm.task
        for c in CAMERAS:
            buf[f"img_{c.split('/')[-1]}"].append(ph.render(height=res, width=res, camera_id=c))
        o = np.asarray(obs, np.float32)
        buf["obs"].append(o)
        buf["goal_now"].append(o[lay["goal"]][:89])  # first lookahead step: 88 keys + sustain
        buf["joints"].append(np.concatenate([o[lay[n]] for n in jnames]))
        buf["tip_pos"].append(np.array([ph.bind(s).xpos for h in task.hands for s in h.fingertip_sites], np.float32))
        # --- action t and its result
        a = np.asarray(pol.predict(obs, deterministic=True), np.float32)
        obs, r, term, trunc, info = env.step(a)
        buf["action"].append(a); buf["reward"].append(np.float32(r))
        buf["key_on"].append(np.asarray(inner_dm_env(env).task.piano.activation, bool).copy())
        done = bool(term or trunc)
    metrics = {k: float(v) for k, v in info.items() if isinstance(k, str) and k.startswith("episode_task/")}
    env.close()
    out = Path(out_dir) / env_id; out.mkdir(parents=True, exist_ok=True)
    stem = f"{policy_spec.split('/')[-1].replace(':', '-').replace('.zip', '')}{'_n' + str(noise) if noise else ''}_s{seed}"
    arrays = {k: np.stack(v) for k, v in buf.items() if v}
    np.savez_compressed(out / f"{stem}.npz", **arrays)
    meta = dict(env_id=env_id, policy=policy_spec, noise=noise, seed=seed, cameras=list(CAMERAS), resolution=res,
                control_hz=20, steps=int(len(buf["action"])), metrics=metrics, sec=round(time.time() - t0, 1),
                arrays={k: list(v.shape) for k, v in arrays.items()},
                obs_layout={k: [v.start, v.stop] for k, v in lay.items()},
                privileged=["tip_pos"], note="tip_pos is simulator state; do not feed it to a policy")
    json.dump(meta, open(out / f"{stem}.json", "w"), indent=1)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--env", nargs="+", default=["OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0"])
    p.add_argument("--policy", default="random")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--res", type=int, default=128)
    a = p.parse_args()
    local_tasks.register_all()
    for env_id in a.env:
        for i in range(a.episodes):
            m = record_episode(env_id, a.policy, a.seed0 + i, a.out, a.res, a.noise)
            print(json.dumps({k: m[k] for k in ("env_id", "policy", "seed", "steps", "sec")} | {"f1": round(m["metrics"].get("episode_task/f1", float("nan")), 4)}), flush=True)


if __name__ == "__main__":
    main()
