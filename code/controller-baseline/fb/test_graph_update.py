"""CPU determinism coverage plus an opt-in-by-hardware CUDA graph equivalence/throughput check."""
import copy
import time
import pytest
import torch

from fb import train_fb as T
from fb.graph_update import GraphedUpdate
from fb.piano_env import LOOK, N_KEYS, OBS_DIM


def _agent(extra=(), device="cpu", batch=32, z=32, hidden=64):
    a = T.build_args(["--clips", "x", "--out", "x", "--experts", "x", "--device", device, "--batch", str(batch),
                      "--z-dim", str(z), "--hidden", str(hidden), "--layers", "2"] + list(extra))
    torch.manual_seed(4)
    return T.Agent(a)


def _batches(a, seed=0, device=None):
    device = device or a.device; b = a.batch; g = torch.Generator(device=device).manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, device=device)
    obs = r(b, OBS_DIM) * .1
    score = (r(b, LOOK, N_KEYS) < .05).float()
    tb = dict(obs=obs, next_obs=obs.roll(1, 0), action=r(b, T.ACT_DIM) * 2 - 1, ach=(r(b, N_KEYS) < .05).float(),
              score=score, next_score=score.roll(1, 0), z=torch.randn(b, a.z_dim, generator=g, device=device),
              term=torch.zeros(b, 1, device=device), trk=(r(b, 1) < .7).float())
    return tb, dict(obs=obs.flip(0), score=score.flip(0), ach=(r(b, a.seq, N_KEYS) < .05).float())


def test_update_is_deterministic_given_noise():
    ag = _agent(); tb, eb = _batches(ag.a); noise = ag.draw_noise(ag.a.batch, ag.a.batch)
    x, y = copy.deepcopy(ag), copy.deepcopy(ag)
    mx, my = x.update(tb, eb, ag.a.batch, noise), y.update(tb, eb, ag.a.batch, noise)
    assert mx.keys() == my.keys()
    for k in mx:
        torch.testing.assert_close(mx[k], my[k], rtol=0, atol=0)
    for k in x.state_dict():
        for p in x.state_dict()[k]:
            torch.testing.assert_close(x.state_dict()[k][p], y.state_dict()[k][p], rtol=0, atol=0)


def test_draw_noise_source_distribution_and_permutation():
    ag = _agent(); n, draws = 257, 300
    src = []
    for _ in range(draws):
        q = ag.draw_noise(n, n)["src"]
        src.append((q >= ag.z_cum).sum(1))
        assert torch.equal(ag.draw_noise(n, n)["perm"].sort().values, torch.arange(n))
    f = torch.cat(src).bincount(minlength=4).float() / (n * draws)
    torch.testing.assert_close(f, torch.tensor([.1, .2, .5, .2]), rtol=0, atol=.015)


@pytest.mark.parametrize("extra", [(), ("--aux", ".5", "--q-loss", ".1", "--disc-relative", "--disc-kin")])
def test_eager_update_variants_are_finite(extra):
    ag = _agent(extra); tb, eb = _batches(ag.a)
    out = ag.update(tb, eb, ag.a.batch)
    assert all(torch.isfinite(v).all() for v in out.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_matches_eager_and_reports_speed():
    # The requested production configuration: correctness is checked after graph warm-up/capture,
    # then the two paths run 200 full-batch updates for a directly useful timing printout.
    small = _agent(("--graph",), "cuda", 64, 32, 64)
    stb, seb = _batches(small.a, 99, "cuda")
    sg = GraphedUpdate(small, stb, seb, small.a.batch)
    se = copy.deepcopy(small); sn = small.draw_noise(small.a.batch, small.a.batch)
    sm, em = sg.replay(stb, seb, sn), se.update(stb, seb, small.a.batch, sn)
    for k in em:
        torch.testing.assert_close(sm[k], em[k], rtol=1e-4, atol=1e-5)
    ag = _agent(("--graph", "--disc-relative", "--disc-kin", "--reg", ".01", "--aux", "0"), "cuda", 1024, 256, 1024)
    tb0, eb0 = _batches(ag.a, 0, "cuda")
    gu = GraphedUpdate(ag, tb0, eb0, ag.a.batch)
    eager = copy.deepcopy(ag)
    batches = [_batches(ag.a, i + 1, "cuda") for i in range(20)]
    noises = [ag.draw_noise(ag.a.batch, ag.a.batch) for _ in batches]
    for (tb, eb), noise in zip(batches, noises):
        gm, em = gu.replay(tb, eb, noise), eager.update(tb, eb, ag.a.batch, noise)
        for k in em:
            torch.testing.assert_close(gm[k], em[k], rtol=1e-4, atol=1e-5)
    for k in ag.state_dict():
        for p in ag.state_dict()[k]:
            torch.testing.assert_close(ag.state_dict()[k][p], eager.state_dict()[k][p], rtol=1e-4, atol=1e-4)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i in range(200):
        tb, eb = _batches(ag.a, 100 + i, "cuda"); eager.update(tb, eb, ag.a.batch, eager.draw_noise(ag.a.batch, ag.a.batch))
    torch.cuda.synchronize(); eager_ms = (time.perf_counter() - t0) * 5
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i in range(200):
        tb, eb = _batches(ag.a, 400 + i, "cuda"); gu(tb, eb)
    torch.cuda.synchronize(); graph_ms = (time.perf_counter() - t0) * 5
    print(f"eager {eager_ms:.2f} ms/update; graphed {graph_ms:.2f} ms/update")
