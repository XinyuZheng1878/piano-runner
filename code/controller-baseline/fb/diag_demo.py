"""Why do planner demos slow FB-CPR down early? Per checkpoint, compare three transition sets under the same networks:
  sac  - SAC expert transitions (the --experts files not in --plan-dir)
  plan - planner demo transitions (--plan-dir)
  own  - fresh on-policy transitions: the run's actor (exploration noise as in training, tracking z) on training-pool clips
For each set: action stats (share at the +-1 bounds, gap to the actor's mean action per joint), normalised-obs
out-of-range share, FB loss / FB-Q TD on a batch of that set alone, D reward, discriminator-critic TD and Q(s, a_data) - Q(s, pi(s)).

usage: python fb/diag_demo.py --run <run dir> [--run ...] --experts <dir,dir> --plan-dir <dir> --clips out/clips.json \
           --eval-clips out/eval_clips.json --out diag.json [--n 4096] [--roll-steps 400] [--roll-envs 8]
"""
import argparse, json, shutil, tempfile, time
from pathlib import Path
import numpy as np
import torch
from fb.piano_env import VecPianoEnv, LOOK, N_KEYS
from fb.train_fb import Agent, Experts, build_args, expert_files

ACT_DIM = 45


def run_args(run, device):
    cfg = json.load(open(Path(run) / "config.json"))
    a = build_args(["--clips", "x", "--out", "x", "--experts", "x"])
    for k, v in cfg.items():
        setattr(a, k, v)
    a.device = device; a.compile = False; a.graph = False; a.amp = "none"
    return a


def load_agent(run, device):
    a = run_args(run, device); agent = Agent(a)
    with tempfile.TemporaryDirectory() as td:  # the live run may rewrite ckpt.pt: copy first, retry on a torn read
        for k in range(5):
            try:
                shutil.copy(Path(run) / "ckpt.pt", Path(td) / "c.pt"); sd = torch.load(Path(td) / "c.pt", map_location=device); break
            except Exception:
                time.sleep(30)
    agent.load_state_dict(sd["agent"])
    for net in (agent.F, agent.B, agent.pi, agent.Q, agent.D, agent.Ft, agent.Bt, agent.Qt):
        net.eval()
    return agent, a, int(sd["steps"])


def expert_set(ex, j, dev, agent):
    i = ex.tr_idx[j]; sc = ex.score[i].to(dev).float()
    return dict(obs=ex.obs[i].to(dev), next_obs=ex.next_obs[j].to(dev), action=ex.act[j].to(dev), ach=ex.ach[i].to(dev),
                score=sc, next_score=ex.next_score[j].to(dev).float(), term=torch.zeros(len(j), 1, device=dev))


def own_set(agent, clips, n_env, steps, seed, dev):
    venv = VecPianoEnv([clips] * n_env, seed=seed); st = venv.reset(); R = {k: [] for k in ("obs", "next_obs", "action", "ach", "score", "next_score", "term")}
    for _ in range(steps):
        z = agent.track_z(st["score"]); acts = agent.act(st["obs"], st["score"], z, mean=False); outs = venv.step(acts)
        R["obs"].append(st["obs"]); R["action"].append(acts); R["score"].append(st["score"])
        R["next_obs"].append(np.stack([o["obs"] for o in outs])); R["ach"].append(np.stack([o["ach"] for o in outs]))
        R["next_score"].append(np.stack([o["score"] for o in outs])); R["term"].append(np.array([[o["terminated"]] for o in outs], np.float32))
        st = dict(obs=np.stack([o.get("reset_obs", o["obs"]) for o in outs]), score=np.stack([o.get("reset_score", o["score"]) for o in outs]))
    venv.close()
    t = lambda k: torch.as_tensor(np.concatenate(R[k]), dtype=torch.float32, device=dev)
    out = {k: t(k) for k in R}
    for k in ("score", "next_score"):
        out[k] = out[k].reshape(-1, LOOK, N_KEYS)
    return out


@torch.no_grad()
def metrics(agent, a, s, bs=1024):
    """s: dict of tensors (one transition set). Returns scalar metrics + per-joint gap."""
    n = s["obs"].shape[0]; acc = {}; gap_j = torch.zeros(ACT_DIM, device=a.device); cnt = 0
    for b0 in range(0, n - bs + 1, bs):
        x = {k: v[b0:b0 + bs] for k, v in s.items()}
        obs = agent.inp(x["obs"], x["score"]); nobs = agent.inp(x["next_obs"], x["next_score"])
        cont = obs[:, agent.cont_i]; z = agent.track_z(x["score"]); act = x["action"]
        mu = agent.pi(obs, z, a.actor_std).mean
        na = agent.pi(nobs, z, a.actor_std).sample(clip=a.stddev_clip)
        disc = a.discount * (1 - x["term"])
        # FB loss and FB-Q TD on this set alone (as in Agent.update, z = tracking z)
        Fs = agent.F(obs, z, act); Bm = agent.B(x["ach"]); tF = agent.Ft(nobs, z, na); tB = agent.Bt(x["ach"])
        Ms = torch.matmul(Fs, Bm.T); tM = agent.unc(torch.matmul(tF, tB.T), a.pess_fb); diff = Ms - disc * tM
        fb = 0.5 * (diff * agent.off).pow(2).sum() / agent.off_sum - torch.diagonal(diff, dim1=1, dim2=2).mean() * Ms.shape[0]
        cov = Bm.T @ Bm / bs + 1e-2 * torch.eye(Bm.shape[1], device=a.device)
        ir = (torch.linalg.solve(cov, Bm.T).T * z).sum(-1); nq = agent.unc((tF * z).sum(-1), a.pess_fb)
        qtd = ((Fs * z).sum(-1).mean(0) - (ir + disc.squeeze(-1) * nq))
        qfb_d = agent.unc((agent.F(obs, z, act) * z).sum(-1), a.pess_actor); qfb_p = agent.unc((agent.F(obs, z, mu) * z).sum(-1), a.pess_actor)
        row = dict(fb_loss=fb, fbq_td_abs=qtd.abs().mean(), fbq_td=qtd.mean(), qfb_data=qfb_d.mean(), qfb_pi=qfb_p.mean(),
                   adv_fb=(qfb_d - qfb_p).mean(), act_bound=(act.abs() >= 0.99).float().mean(), pi_bound=(mu.abs() >= 0.99).float().mean(),
                   act_absmean=act.abs().mean(), gap=(act - mu).abs().mean(), gap_big=((act - mu).abs() > 0.5).float().mean(),
                   obs_clamped=(cont.abs() >= 9.99).float().mean(), obs_absmean=cont.abs().mean(),
                   prevact_absmean=x["obs"][:, -ACT_DIM:].abs().mean())
        if a.reg > 0:
            fd = agent.d_norm(agent.fk.features(x["obs"])) if agent.fk is not None else agent.d_in(obs)
            sg = torch.sigmoid(agent.D.compute_logits(fd, z)).clamp(1e-7, 1 - 1e-7); r = sg.log() - (1 - sg).log()
            Qd = agent.Q(obs, z, act); tq = r + disc * agent.unc(agent.Qt(nobs, z, na), a.pess_critic)
            qd_d = agent.unc(Qd, a.pess_actor); qd_p = agent.unc(agent.Q(obs, z, mu), a.pess_actor)
            row.update(d_reward=r.mean(), dq_td_abs=(Qd.mean(0) - tq).abs().mean(), dq_td=(Qd.mean(0) - tq).mean(),
                       qd_data=qd_d.mean(), qd_pi=qd_p.mean(), adv_d=(qd_d - qd_p).mean())
        for k, v in row.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        gap_j += (act - mu).abs().mean(0); cnt += 1
    out = {k: round(v / cnt, 4) for k, v in acc.items()}; out["n"] = cnt * bs
    out["gap_per_joint"] = [round(float(x), 3) for x in gap_j / cnt]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True); ap.add_argument("--experts", required=True); ap.add_argument("--plan-dir", required=True)
    ap.add_argument("--clips", required=True); ap.add_argument("--eval-clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4096); ap.add_argument("--roll-steps", type=int, default=400); ap.add_argument("--roll-envs", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--seed", type=int, default=0)
    g = ap.parse_args(argv); torch.manual_seed(g.seed); dev = g.device
    files = expert_files(g.experts.split(","), [])
    ex = Experts(files, 8, "cpu", -1.0, [g.plan_dir])
    ps, pa = ex.tr_pools; rng = torch.Generator().manual_seed(g.seed)
    pick = lambda p: p[torch.randint(0, len(p), (g.n,), generator=rng)]
    js, jp = pick(ps), pick(pa)
    held = {c["file"] for c in json.load(open(g.eval_clips))["clips"]}
    pool = [c for c in json.load(open(g.clips))["clips"] if c["file"] not in held]
    pool = [pool[i] for i in np.random.default_rng(g.seed).choice(len(pool), min(64, len(pool)), replace=False)]
    res = dict(data={}, runs={})
    pl = ex.act[pa]; sa = ex.act[ps]   # pure data stats, no model
    for name, A_ in (("plan", pl), ("sac", sa)):
        res["data"][name] = dict(n=int(len(A_)), bound=round(float((A_.abs() >= 0.99).float().mean()), 4), absmean=round(float(A_.abs().mean()), 4),
                                 std=round(float(A_.std(0).mean()), 4), dact=round(float((A_[1:] - A_[:-1]).abs().mean()), 4),
                                 bound_per_joint=[round(float(x), 3) for x in (A_.abs() >= 0.99).float().mean(0)])
    for run in g.run:
        agent, a, step = load_agent(run, dev); t0 = time.time()
        sets = dict(sac=expert_set(ex, js, dev, agent), plan=expert_set(ex, jp, dev, agent),
                    own=own_set(agent, pool, g.roll_envs, g.roll_steps, g.seed, dev))
        res["runs"][Path(run).name] = dict(step=step, **{k: metrics(agent, a, v) for k, v in sets.items()})
        print(Path(run).name, step, f"{time.time() - t0:.0f}s", {k: {m: x for m, x in res["runs"][Path(run).name][k].items() if not isinstance(x, list)} for k in sets}, flush=True)
        json.dump(res, open(g.out, "w"), indent=1)


if __name__ == "__main__":
    main()
