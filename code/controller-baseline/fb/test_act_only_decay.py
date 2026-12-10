"""--act-only-decay: expert transitions split by source (act_only = --d-exclude files) at a given share; None keeps pooled sampling."""
import os, tempfile
import numpy as np, torch
from fb import train_fb as T


def _mk(p, n, val):
    np.savez(p, obs=np.full((n, T.OBS_DIM), val, np.float32), next_obs=np.zeros((n, T.OBS_DIM), np.float32),
             ach=np.zeros((n, T.N_KEYS), np.uint8), act=np.full((n, T.ACT_DIM), val, np.float32),
             score=np.zeros((n, T.LOOK * T.N_KEYS), np.uint8), next_score=np.zeros((n, T.LOOK * T.N_KEYS), np.uint8), ep=np.zeros(n, np.int32))


def test_act_only_share():
    d = tempfile.mkdtemp(); a, b = os.path.join(d, "sac"), os.path.join(d, "plan"); os.makedirs(a); os.makedirs(b)
    _mk(a + "/e.npz", 300, 1.0); _mk(b + "/p.npz", 100, 2.0)
    E = T.Experts([a + "/e.npz", b + "/p.npz"], 8, "cpu", d_skip_dirs=[b])
    assert E.ao_share == 0.25 and E.source_windows["sac"] > 0
    ag = type("A", (), {"track_z": staticmethod(lambda s: torch.zeros(len(s), 4))})()
    share = lambda f: float((E.transitions(4000, "cpu", ag, f)["action"][:, 0] == 2).float().mean())
    assert share(0.0) == 0.0 and share(1.0) == 1.0 and share(0.25) == 0.25 and abs(share(None) - 0.25) < 0.03
    assert T.build_args(["--clips", "x", "--out", "y", "--experts", "x", "--act-only-decay", "2e6"]).act_only_decay == 2e6
