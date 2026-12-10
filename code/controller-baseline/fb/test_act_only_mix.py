"""--act-only-mix keeps SAC and --d-exclude transition shares separate."""
import os, tempfile
import numpy as np, pytest, torch
from fb import train_fb as T


def _mk(p, n, val):
    np.savez(p, obs=np.full((n, T.OBS_DIM), val, np.float32), next_obs=np.zeros((n, T.OBS_DIM), np.float32),
             ach=np.zeros((n, T.N_KEYS), np.uint8), act=np.full((n, T.ACT_DIM), val, np.float32),
             score=np.zeros((n, T.LOOK * T.N_KEYS), np.uint8), next_score=np.zeros((n, T.LOOK * T.N_KEYS), np.uint8), ep=np.zeros(n, np.int32))


def test_act_only_mix():
    d = tempfile.mkdtemp(); sac, plan = os.path.join(d, "sac"), os.path.join(d, "plan"); os.makedirs(sac); os.makedirs(plan)
    _mk(sac + "/e.npz", 300, 1.0); _mk(plan + "/p.npz", 100, 2.0)
    experts = T.Experts([sac + "/e.npz", plan + "/p.npz"], 8, "cpu", d_skip_dirs=[plan])
    agent = type("A", (), {"track_z": staticmethod(lambda s: torch.zeros(len(s), 4))})()

    ex, k_total = T.expert_batch(experts, 1000, 0.1, 0.05, 0, 0, "cpu", agent)
    assert k_total == 150
    assert (ex["action"][:, 0] == 1).sum() == 100
    assert (ex["action"][:, 0] == 2).sum() == 50

    draws = [T.expert_batch(experts, 1000, 0.1, 0, 0, 0, "cpu", agent)[0]["action"][:, 0] for _ in range(20)]
    pooled = torch.cat(draws)
    assert len(pooled) == 2000
    assert abs(float((pooled == 2).float().mean()) - experts.ao_share) < 0.03
    assert T.build_args(["--clips", "x", "--out", "y", "--experts", "x", "--act-only-mix", "0.05"]).act_only_mix == 0.05
    with pytest.raises(AssertionError, match="act-only-decay"):
        T.expert_batch(experts, 1000, 0.1, 0.05, 0, 1, "cpu", agent)
