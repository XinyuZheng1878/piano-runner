"""--keys-onoff / --obs-delay-max / --act-delay-max: key on/off matches the piano's own activation, delays shift
the policy's view and the applied action by the drawn number of steps, flags parse."""
import json
import numpy as np, pytest
from fb.piano_env import Degrade, keys_onoff, KEY_ON_THR, OBS_DIM, S_OBS_KEYS


def test_threshold_values():
    o = np.zeros((4, OBS_DIM), np.float32)
    o[0, 104 + 3] = 0.868; o[1, 104 + 3] = 0.870        # key 3 (C1) white: threshold 0.8689
    o[2, 104 + 1] = 0.901; o[3, 104 + 1] = 0.902        # key 1 (A#0) black: threshold 0.9016
    k = keys_onoff(o)[:, S_OBS_KEYS]
    assert k[0, 3] == 0 and k[1, 3] == 1 and k[2, 1] == 0 and k[3, 1] == 1
    assert abs(KEY_ON_THR[3] - 0.8689) < 1e-3 and abs(KEY_ON_THR[1] - 0.9016) < 1e-3
    assert keys_onoff(o)[:, :104].sum() == 0  # nothing else touched


def test_matches_sim_activation():
    E = pytest.importorskip("seg_env")
    from fb.piano_env import FBView, WEIGHTS
    clips = json.load(open("out/clips.json"))["clips"]
    env = E.make_seg_env([clips[108]], seed=0, weights=WEIGHTS, finger_ahead=True)
    full, _ = env.reset(); v = FBView(env); v.reset_view(); rng = np.random.default_rng(0)
    seen_on = 0
    for _ in range(60):
        full, *_ = env.step(rng.uniform(-1, 1, 45).astype(np.float32))
        o, ach, _ = v(full)
        assert np.array_equal(keys_onoff(o)[S_OBS_KEYS] > 0.5, ach > 0.5)
        seen_on += int(ach.sum())
    assert seen_on > 0


def test_obs_delay():
    seen = set()
    for seed in range(20):
        d = Degrade(seed, obs_delay_max=2)
        seen.add(d.od)
        outs = [d.obs(np.full(OBS_DIM, float(t), np.float32))[0] for t in range(6)]
        assert outs == [max(0, t - d.od) for t in range(6)]
        d.new_episode(); assert d.obuf == []
    assert seen == {0, 1, 2}


def test_act_delay():
    d = Degrade(3, act_delay_max=1)
    while d.ad != 1:
        d.new_episode()
    got = [float(d.act(np.full(45, t, np.float32))[0]) for t in range(4)]
    assert got == [0, 0, 1, 2]   # the first action is held, then everything is one step late


def test_defaults_are_identity():
    d = Degrade(0); o = np.random.default_rng(0).random(OBS_DIM).astype(np.float32)
    assert d.obs(o) is o and d.act(o[:45]) is not None and np.array_equal(d.act(o[:45]), o[:45])


def test_flags():
    from fb.train_fb import build_args
    a = build_args(["--clips", "x", "--out", "x", "--experts", "x", "--keys-onoff", "--obs-delay-max", "1", "--act-delay-max", "1"])
    assert a.keys_onoff and a.obs_delay_max == 1 and a.act_delay_max == 1
    b = build_args(["--clips", "x", "--out", "x", "--experts", "x"])
    assert not b.keys_onoff and b.obs_delay_max == 0 and b.act_delay_max == 0
