"""--amp bf16 / --compile change only speed: same nets, same state_dict keys, losses close to fp32 on identical batches."""
import numpy as np
import torch

from fb import train_fb as T
from fb.piano_env import LOOK, N_KEYS, OBS_DIM

TAKE = __import__("pathlib").Path(__file__).resolve().parents[3] / "work/hd_shadow/shadow_202612020135.npz"


def _batches(b, L, z_dim, seed):
    g = torch.Generator().manual_seed(seed); o = torch.as_tensor(np.load(TAKE)["obs"][:b], dtype=torch.float32)
    obs = torch.cat([o, torch.zeros(b, OBS_DIM - o.shape[1])], 1) if o.shape[1] < OBS_DIM else o[:, :OBS_DIM]
    sc = lambda *s: (torch.rand(*s, generator=g) < .05).float()
    tb = dict(obs=obs, next_obs=obs.roll(1, 0), action=torch.rand(b, T.ACT_DIM, generator=g) * 2 - 1, ach=sc(b, N_KEYS),
              score=sc(b, LOOK, N_KEYS), next_score=sc(b, LOOK, N_KEYS), z=torch.randn(b, z_dim, generator=g),
              term=torch.zeros(b, 1), trk=(torch.rand(b, 1, generator=g) < .7).float())
    return tb, dict(obs=obs.flip(0), score=sc(b, LOOK, N_KEYS), ach=sc(b, L, N_KEYS))


def _run(extra, n=3):
    a = T.build_args(["--clips", "x", "--out", "x", "--experts", "x", "--device", "cpu", "--batch", "64", "--z-dim", "32",
                      "--hidden", "64", "--disc-kin", "--disc-relative"] + extra)
    torch.manual_seed(0); ag = T.Agent(a); out = []
    for i in range(n):
        tb, eb = _batches(64, a.seq, a.z_dim, i); torch.manual_seed(100 + i)
        out.append({k: float(v) for k, v in ag.update(tb, eb, 64).items()})
    return ag, out


def test_bf16_close_and_keys():
    a0, l0 = _run([]); a1, l1 = _run(["--amp", "bf16"])
    assert a0.state_dict().keys() == a1.state_dict().keys()
    assert all(a0.state_dict()[k].keys() == a1.state_dict()[k].keys() for k in a0.state_dict())
    for x, y in zip(l0, l1):
        for k in x:
            assert np.isfinite(y[k]), k
            assert abs(x[k] - y[k]) <= .05 * abs(x[k]) + .05, (k, x[k], y[k])


def test_compile_matches():
    _, l0 = _run([]); _, l2 = _run(["--compile"])
    for x, y in zip(l0, l2):
        for k in x:
            assert abs(x[k] - y[k]) <= 1e-3 * abs(x[k]) + 1e-4, (k, x[k], y[k])


def test_replay_add_accepts_tensors():
    rb = T.Replay(16, 8, "cpu"); n = 4
    rb.add(obs=np.zeros((n, OBS_DIM), np.float32), next_obs=np.zeros((n, OBS_DIM), np.float32), action=np.zeros((n, T.ACT_DIM)),
           ach=np.zeros((n, N_KEYS)), score=np.zeros((n, LOOK, N_KEYS)), next_score=np.zeros((n, LOOK, N_KEYS)),
           z=torch.ones(n, 8), term=np.zeros((n, 1)), trk=np.ones((n, 1)))
    assert rb.n == n and float(rb.d["z"][:n].sum()) == n * 8
