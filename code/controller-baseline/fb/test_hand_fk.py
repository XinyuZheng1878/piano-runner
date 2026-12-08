"""python -m pytest fb/test_hand_fk.py  (from controller-baseline, PYTHONPATH=.:../../stubs)"""
import json
from pathlib import Path
import numpy as np
import torch
import seg_env as E
from fb.piano_env import FBView, WEIGHTS
from fb.hand_fk import HandFK, N_FEAT

_C = json.load(open(Path(__file__).resolve().parents[1] / "out/clips.json"))["clips"][0]


def _setup():
    env = E.make_seg_env([_C], seed=0, weights=WEIGHTS); env.reset(); v = FBView(env); v.reset_view()
    hands = [v.task.hands[1], v.task.hands[0]]                       # lh, rh = obs order
    return v, hands, HandFK(v.physics, hands, "cpu")


def _random_pose(v, hands, rng):
    ph = v.physics; q52 = []
    for h in hands:
        b = ph.bind(h.joints); lo, hi = np.array(b.range).T
        q = rng.uniform(lo, hi); b.qpos = q; q52.append(q)
    ph.forward()
    return np.concatenate(q52)


def _mj_palm_tips(v, hands, fk):
    ph = v.physics; out = []
    for h, hand in enumerate(hands):
        palm = [j for j in hand.joints if j.name.endswith("WRJ1")][0]
        bid = ph.model.jnt_bodyid[ph.bind(palm).element_id]
        p, R = ph.data.xpos[bid], ph.data.xmat[bid].reshape(3, 3)
        w = np.array([ph.bind(s).xpos for s in hand.fingertip_sites])
        out.append((w - p) @ R / fk.h[h]["palm_width"])
    return np.stack(out)


def test_fk_matches_mujoco_under_random_whole_hand_pose():
    v, hands, fk = _setup(); rng = np.random.default_rng(0)
    for _ in range(20):
        q52 = _random_pose(v, hands, rng)
        ref = _mj_palm_tips(v, hands, fk)
        for h in range(2):
            got = fk.tips(torch.as_tensor(q52[26 * h:26 * h + 26][2:24], dtype=torch.float64)[None], h)[0].numpy()
            assert np.abs(got - ref[h]).max() < 1e-6, np.abs(got - ref[h]).max()


def test_features_ignore_wrist_forearm_keys_actions():
    v, hands, fk = _setup(); rng = np.random.default_rng(1)
    obs = rng.normal(size=(64, 268)).astype(np.float32)
    f0 = fk.features(obs)
    o2 = obs.copy()
    for h in range(2):                                   # wrist, forearm slide/lift and their deltas
        for c in (0, 1, 24, 25):
            o2[:, 26 * h + c] += rng.normal(size=64); o2[:, 52 + 26 * h + c] += rng.normal(size=64)
    o2[:, 104:268] = rng.normal(size=(64, 164))           # keys, sustain, world fingertips, previous action
    assert torch.equal(f0, fk.features(o2))
    assert f0.shape == (64, N_FEAT) and len(fk.names()) == N_FEAT and torch.isfinite(f0).all()


def test_palm_frame_invariant_to_global_rigid_motion():
    """palm-local tips from world points do not change when hand and palm move together (rotation + translation)."""
    v, hands, fk = _setup(); rng = np.random.default_rng(2)
    _random_pose(v, hands, rng); ph = v.physics
    hand = hands[1]; palm = [j for j in hand.joints if j.name.endswith("WRJ1")][0]
    bid = ph.model.jnt_bodyid[ph.bind(palm).element_id]
    p, R = ph.data.xpos[bid].copy(), ph.data.xmat[bid].reshape(3, 3).copy()
    w = np.array([ph.bind(s).xpos for s in hand.fingertip_sites])
    A, _ = np.linalg.qr(rng.normal(size=(3, 3))); A *= np.sign(np.linalg.det(A)); t = rng.normal(size=3)
    a = (w - p) @ R; b = ((w @ A.T + t) - (A @ p + t)) @ (A @ R)
    assert np.abs(a - b).max() < 1e-9
