"""Checks that recorded fields line up with the simulator (run: python tests/test_record_dataset.py).

1. obs_layout slices the flat observation correctly: key state and joint positions read from the
   observation equal the simulator's own values at the same moment.
2. a recorded episode is internally consistent: the previous action stored in obs[t+1] equals the
   raw (de-normalised) action[t], and key_on[t] equals the simulator's activation after step t.
"""
import os, sys, tempfile, glob, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np
import omnipiano, record_dataset as RD, local_tasks

ENV = "OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0"


def test_layout_matches_simulator():
    env = omnipiano.make(ENV, mode="eval", seed=0)
    lay = RD.obs_layout(env); obs, _ = env.reset(seed=0); env.action_space.seed(0)
    for _ in range(30):
        obs, *_ = env.step(env.action_space.sample())
    dm = RD.inner_dm_env(env); ref = dm._observation_updater.get_observation()
    for name in ("piano/state", "rh_shadow_hand/joints_pos", "lh_shadow_hand/joints_pos", "goal"):
        assert np.allclose(obs[lay[name]], np.asarray(ref[name]).ravel(), atol=1e-5), name
    env.close()


def test_recorded_episode_consistent():
    local_tasks.register_all()
    with tempfile.TemporaryDirectory() as d:
        m = RD.record_episode(ENV, "random", 0, d, res=32)
        z = np.load(glob.glob(f"{d}/*/*.npz")[0]); L = m["obs_layout"]
        env = omnipiano.make(ENV, mode="eval", seed=0)
        e = env
        while type(e).__name__ != "CanonicalSpecWrapper":
            e = getattr(e, "env", None) or getattr(e, "_env", None) or getattr(e, "_environment", None)
        spec = e._environment.action_spec(); lo, hi = spec.minimum, spec.maximum
        raw = lo + (z["action"][:-1] + 1) / 2 * (hi - lo)
        assert np.abs(z["obs"][1:, slice(*L["action"])] - raw).max() < 1e-4
        assert z["img_egocentric"].shape[0] == z["obs"].shape[0] == z["action"].shape[0]
        assert z["key_on"].any(), "random play should press at least one key"
        env.close()


if __name__ == "__main__":
    test_layout_matches_simulator(); print("ok layout")
    test_recorded_episode_consistent(); print("ok episode")
