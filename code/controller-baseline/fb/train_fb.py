"""FB-CPR for the piano: one policy pi(s, z) that plays any score, where the intent z comes from the score.

  B(keys)        : which keys sound -> latent (d). Only key states, so any score can be encoded without a robot.
  F(s, a, z)     : where the hands/keys will be in the future when following intent z (successor features).
  pi(s, z)       : picks a with max F(s, a, z).z  (+ a small "play like the specialists" critic from a
                   z-conditioned discriminator, as FB-CPR / Meta Motivo / BFM-Zero).
  tracking z_t   = P( sum_k lam^k B(score frame k) ), k < L : the next L score frames are the way-points.

Losses / networks follow Meta Motivo's FB-CPR (fb/nets.py is their nn_models.py, CC BY-NC 4.0).
Changes for the piano: B sees only the 88 key states (goal space); expert z = window of the expert's key states;
an extra z source "score of this transition" (the tracking intent the env would give there); rollouts track the
score in a fraction of episodes.

usage: PYTHONPATH=omnipiano-setup:controller-baseline python controller-baseline/fb/train_fb.py \
          --clips controller-baseline/out/clips.json --experts <dir of record_expert npz> --out runs/fb1 \
          [--envs 64] [--steps 30000000] [--device cuda]
"""
import argparse, copy, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as Fn
from torch import autograd

from fb import nets
from fb.piano_env import N_KEYS, LOOK, OBS_DIM, VecPianoEnv

ACT_DIM = 45


# ----------------------------------------------------------------------------------------------- config
def cfg_ns(**kw):
    return argparse.Namespace(**kw)


def build_args(argv=None):
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--clips", required=True); A("--experts", required=True); A("--out", required=True)
    A("--envs", type=int, default=64); A("--steps", type=int, default=30_000_000)
    A("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    A("--buffer", type=int, default=2_000_000); A("--buffer-device", default="cpu")
    A("--seed-steps", type=int, default=50_000); A("--update-every", type=int, default=10, help="env steps per env between update bursts")
    A("--utd", type=float, default=0.1, help="gradient updates per env step")
    A("--z-dim", type=int, default=256); A("--hidden", type=int, default=1024); A("--layers", type=int, default=2)
    A("--batch", type=int, default=1024); A("--discount", type=float, default=0.9)
    A("--seq", type=int, default=8, help="L: score / expert frames averaged into one z"); A("--lam", type=float, default=1.0)
    A("--lr-f", type=float, default=1e-4); A("--lr-b", type=float, default=1e-5); A("--lr-actor", type=float, default=1e-4)
    A("--lr-critic", type=float, default=1e-4); A("--lr-disc", type=float, default=1e-5)
    A("--ortho", type=float, default=100.0); A("--q-loss", type=float, default=0.1)
    A("--reg", type=float, default=0.01, help="weight of the discriminator critic in the actor loss (0 = pure FB)")
    A("--aux", type=float, default=0.0, help="weight of a direct key-reward critic, used on samples whose z is the score's tracking z")
    A("--ratio-goal", type=float, default=0.1); A("--ratio-expert", type=float, default=0.2)
    A("--ratio-score", type=float, default=0.5); A("--relabel", type=float, default=0.8)
    A("--mix-expert", type=float, default=0.1, help="fraction of each FB batch taken from the expert transitions")
    A("--track-prob", type=float, default=0.7, help="fraction of rollout episodes driven by the score's tracking z")
    A("--z-every", type=int, default=40, help="free episodes: steps between new z")
    A("--actor-std", type=float, default=0.2); A("--stddev-clip", type=float, default=0.3)
    A("--tau-fb", type=float, default=0.01); A("--tau-critic", type=float, default=0.005)
    A("--pess-fb", type=float, default=0.0); A("--pess-actor", type=float, default=0.5); A("--pess-critic", type=float, default=0.5)
    A("--eval-every", type=int, default=500_000); A("--eval-unseen", type=int, default=10)
    A("--save-every", type=int, default=1_000_000); A("--seed", type=int, default=0)
    A("--torch-threads", type=int, default=8); A("--compile", action="store_true")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------- agent
class Agent:
    def __init__(self, a):
        self.a, d, dev = a, a.z_dim, a.device
        fcfg = cfg_ns(hidden_dim=a.hidden, model="simple", hidden_layers=a.layers, embedding_layers=2,
                      num_parallel=2, ensemble_mode="batch")
        acfg = cfg_ns(hidden_dim=a.hidden, model="simple", hidden_layers=a.layers, embedding_layers=2)
        self.B = nets.build_backward(N_KEYS, d, cfg_ns(hidden_dim=256, hidden_layers=1, norm=True)).to(dev)
        self.F = nets.build_forward(OBS_DIM, d, ACT_DIM, fcfg).to(dev)
        self.pi = nets.build_actor(OBS_DIM, d, ACT_DIM, acfg).to(dev)
        self.Q = nets.build_forward(OBS_DIM, d, ACT_DIM, fcfg, output_dim=1).to(dev)
        self.D = nets.build_discriminator(OBS_DIM, d, cfg_ns(hidden_dim=1024, hidden_layers=3)).to(dev)
        self.QA = nets.build_forward(OBS_DIM, d, ACT_DIM, fcfg, output_dim=1).to(dev)
        for m in (self.B, self.F, self.pi, self.Q, self.D, self.QA):
            m.apply(nets.weight_init)
        self.norm = torch.nn.BatchNorm1d(OBS_DIM, affine=False, momentum=0.01).to(dev)
        self.Bt, self.Ft, self.Qt, self.QAt = (copy.deepcopy(x) for x in (self.B, self.F, self.Q, self.QA))
        self.opt = dict(F=torch.optim.Adam(self.F.parameters(), lr=a.lr_f), B=torch.optim.Adam(self.B.parameters(), lr=a.lr_b),
                        pi=torch.optim.Adam(self.pi.parameters(), lr=a.lr_actor), Q=torch.optim.Adam(self.Q.parameters(), lr=a.lr_critic),
                        D=torch.optim.Adam(self.D.parameters(), lr=a.lr_disc), QA=torch.optim.Adam(self.QA.parameters(), lr=a.lr_critic))
        n = a.batch
        self.off = 1 - torch.eye(n, device=dev); self.off_sum = self.off.sum()
        w = torch.tensor([a.lam ** k for k in range(a.seq)], device=dev)
        self.win_w = w / w.sum()

    # --- z helpers
    def project(self, z):
        return math.sqrt(z.shape[-1]) * Fn.normalize(z, dim=-1)

    def sample_z(self, n):
        return self.project(torch.randn(n, self.a.z_dim, device=self.a.device))

    @torch.no_grad()
    def track_z(self, score):
        """score: (n, LOOK, 88) -> tracking intent from the first L frames."""
        s = torch.as_tensor(score[:, :self.a.seq], dtype=torch.float32, device=self.a.device)
        b = self.B(s.reshape(-1, N_KEYS)).reshape(s.shape[0], self.a.seq, -1)
        return self.project((b * self.win_w[None, :, None]).sum(1))

    def normalize(self, x, update=False):
        if update:
            self.norm.train(); self.norm(x)
        self.norm.eval()
        with torch.no_grad():
            return self.norm(x)

    @torch.no_grad()
    def act(self, obs, z, mean=True):
        o = self.normalize(torch.as_tensor(obs, device=self.a.device))
        dist = self.pi(o, z, self.a.actor_std)
        return (dist.mean if mean else dist.sample()).cpu().numpy()

    @staticmethod
    def unc(preds, pen):  # mean - pen * mean pairwise disagreement, over the ensemble dim 0
        m = preds.mean(0)
        if pen == 0:
            return m
        d = (preds.unsqueeze(0) - preds.unsqueeze(1)).abs().sum((0, 1)) / (preds.shape[0] ** 2 - preds.shape[0])
        return m - pen * d

    # --- one gradient update
    def update(self, tb, eb):
        a = self.a
        obs = self.normalize(tb["obs"], update=True); nobs = self.normalize(tb["next_obs"], update=True)
        act, nach, z_roll, score = tb["action"], tb["ach"], tb["z"], tb["score"]
        disc = a.discount * (1 - tb["term"])
        eobs = self.normalize(eb["obs"]); L = a.seq
        with torch.no_grad():
            be = self.B(eb["ach"]).reshape(-1, L, a.z_dim)
            ez = self.project((be * self.win_w[None, :, None]).sum(1)).repeat_interleave(L, 0)
        m = {}
        # discriminator: expert (obs, z_expert) vs online (obs, z used in the rollout)
        if a.reg > 0:
            el = self.D.compute_logits(eobs, ez); ul = self.D.compute_logits(obs, z_roll)
            dl = (-Fn.logsigmoid(el) + Fn.softplus(ul)).mean()
            al = torch.rand(obs.shape[0], 1, device=obs.device)
            xi = (al * eobs + (1 - al) * obs).requires_grad_(True); zi = (al * ez + (1 - al) * z_roll).requires_grad_(True)
            g = autograd.grad(self.D.compute_logits(xi, zi).sum(), [xi, zi], create_graph=True)
            gp = ((torch.cat(g, 1).norm(2, dim=1) - 1) ** 2).mean()
            self.opt["D"].zero_grad(set_to_none=True); (dl + 10.0 * gp).backward(); self.opt["D"].step()
            m["disc_loss"] = dl.detach()
        # z for this batch: goal / expert window / own score window / random, relabel a fraction
        with torch.no_grad():
            n = obs.shape[0]
            z = self.sample_z(n)
            src = torch.multinomial(torch.tensor([a.ratio_goal, a.ratio_expert, a.ratio_score,
                                                  max(0.0, 1 - a.ratio_goal - a.ratio_expert - a.ratio_score)],
                                                 device=obs.device), n, replacement=True)[:, None]
            zg = self.project(self.B(nach[torch.randperm(n, device=obs.device)]))
            zs = self.track_z(score)
            z = torch.where(src == 0, zg, z); z = torch.where(src == 1, ez[torch.randperm(n, device=obs.device)], z)
            z = torch.where(src == 2, zs, z)
            rel = torch.rand(n, 1, device=obs.device) < a.relabel
            z = torch.where(rel, z, z_roll)
            on_score = torch.where(rel, src == 2, tb["trk"] > 0.5).float()  # z = tracking z of this score
        # FB
        with torch.no_grad():
            na = self.pi(nobs, z, a.actor_std).sample(clip=a.stddev_clip)
            tF = self.Ft(nobs, z, na); tB = self.Bt(nach)
            tM = self.unc(torch.matmul(tF, tB.T), a.pess_fb)
        Fs = self.F(obs, z, act); Bm = self.B(nach)
        Ms = torch.matmul(Fs, Bm.T)
        diff = Ms - disc * tM
        fb = 0.5 * (diff * self.off).pow(2).sum() / self.off_sum - torch.diagonal(diff, dim1=1, dim2=2).mean() * Ms.shape[0]
        C = Bm @ Bm.T
        orth = 0.5 * (C * self.off).pow(2).sum() / self.off_sum - C.diag().mean()
        loss = fb + a.ortho * orth
        if a.q_loss > 0:
            with torch.no_grad():
                nq = self.unc((tF * z).sum(-1), a.pess_fb)
                cov = Bm.T @ Bm / Bm.shape[0]
                ir = ((Bm @ torch.linalg.inv(cov + 1e-6 * torch.eye(cov.shape[0], device=cov.device))) * z).sum(-1)
                tq = ir + disc.squeeze(-1) * nq
            q = 0.5 * Fs.shape[0] * Fn.mse_loss((Fs * z).sum(-1), tq.expand(Fs.shape[0], -1))
            loss = loss + a.q_loss * q
        self.opt["F"].zero_grad(set_to_none=True); self.opt["B"].zero_grad(set_to_none=True)
        loss.backward(); self.opt["F"].step(); self.opt["B"].step()
        m.update(fb=fb.detach(), orth=orth.detach())
        # discriminator critic
        if a.reg > 0:
            with torch.no_grad():
                s = torch.sigmoid(self.D.compute_logits(obs, z)).clamp(1e-7, 1 - 1e-7)
                r = s.log() - (1 - s).log()
                nv = self.unc(self.Qt(nobs, z, na), a.pess_critic)
                tq = r + disc * nv
            Qs = self.Q(obs, z, act)
            ql = 0.5 * Qs.shape[0] * Fn.mse_loss(Qs, tq.expand(Qs.shape[0], -1, -1))
            self.opt["Q"].zero_grad(set_to_none=True); ql.backward(); self.opt["Q"].step()
            m["disc_r"] = r.mean()
        # direct key reward critic (only meaningful where z is this transition's score intent)
        if a.aux > 0:
            with torch.no_grad():
                want = score[:, 0]; on = nach
                rk = ((on * want).sum(-1) - (on * (1 - want)).sum(-1) - ((1 - on) * want).sum(-1)) / want.sum(-1).clamp(min=1)
                nva = self.unc(self.QAt(nobs, z, na), a.pess_critic)
                tqa = rk[:, None] + disc * nva
            QAs = self.QA(obs, z, act)
            w = on_score[None].expand(QAs.shape[0], -1, -1)
            qal = 0.5 * QAs.shape[0] * ((QAs - tqa.expand(QAs.shape[0], -1, -1)).pow(2) * w).sum() / w.sum().clamp(min=1)
            self.opt["QA"].zero_grad(set_to_none=True); qal.backward(); self.opt["QA"].step()
            m["key_r"] = (rk[:, None] * on_score).sum() / on_score.sum().clamp(min=1)
        # actor
        pa = self.pi(obs, z, a.actor_std).sample(clip=a.stddev_clip)
        qfb = self.unc((self.F(obs, z, pa) * z).sum(-1), a.pess_actor)
        al = -qfb.mean()
        if a.reg > 0:
            qd = self.unc(self.Q(obs, z, pa), a.pess_actor)
            al = al - qd.mean() * a.reg * qfb.abs().mean().detach()
        if a.aux > 0:
            qa = self.unc(self.QA(obs, z, pa), a.pess_actor)
            al = al - a.aux * qfb.abs().mean().detach() * (qa * on_score).sum() / on_score.sum().clamp(min=1)
        self.opt["pi"].zero_grad(set_to_none=True); al.backward(); self.opt["pi"].step()
        m["q_fb"] = qfb.mean().detach()
        with torch.no_grad():
            for net, tgt, tau in ((self.F, self.Ft, a.tau_fb), (self.B, self.Bt, a.tau_fb), (self.Q, self.Qt, a.tau_critic), (self.QA, self.QAt, a.tau_critic)):
                nets.soft_update_params(net, tgt, tau)
        return m

    def state_dict(self):
        return {k: getattr(self, k).state_dict() for k in ("B", "F", "pi", "Q", "D", "QA", "norm", "Bt", "Ft", "Qt", "QAt")}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            getattr(self, k).load_state_dict(v)
        if "Bt" not in sd:  # old checkpoints: targets start from the loaded nets
            self.Bt, self.Ft, self.Qt, self.QAt = (copy.deepcopy(x) for x in (self.B, self.F, self.Q, self.QA))


# ----------------------------------------------------------------------------------------------- buffers
class Replay:
    SPEC = dict(obs=(OBS_DIM, torch.float32), next_obs=(OBS_DIM, torch.float32), action=(ACT_DIM, torch.float32),
                ach=(N_KEYS, torch.uint8), score=(LOOK * N_KEYS, torch.uint8), z=(None, torch.float32), term=(1, torch.float32), trk=(1, torch.float32))

    def __init__(self, cap, z_dim, device):
        self.cap, self.n, self.i, self.dev = cap, 0, 0, device
        self.d = {k: torch.zeros(cap, dim or z_dim, dtype=t, device=device) for k, (dim, t) in self.SPEC.items()}

    def add(self, **kw):
        k = len(kw["obs"]); idx = (torch.arange(k) + self.i) % self.cap
        for key, v in kw.items():
            self.d[key][idx.to(self.dev)] = torch.as_tensor(np.asarray(v)).reshape(k, -1).to(self.d[key].dtype).to(self.dev)
        self.i = (self.i + k) % self.cap; self.n = min(self.n + k, self.cap)

    def sample(self, b, dev):
        idx = torch.randint(0, self.n, (b,), device=self.dev)
        out = {k: v[idx].to(dev, non_blocking=True) for k, v in self.d.items()}
        out["ach"] = out["ach"].float(); out["score"] = out["score"].float().reshape(b, LOOK, N_KEYS)
        return out


class Experts:
    """Windows of L consecutive expert steps (within one episode)."""

    def __init__(self, files, L, device):
        O, A, starts = [], [], []; off = 0; T = {k: [] for k in ("next_obs", "act", "score")}
        for f in files:
            d = np.load(f); ep = d["ep"]
            O.append(d["obs"]); A.append(d["ach"])
            if all(k in d.files for k in T):
                for k in T:
                    T[k].append(d[k])
            for e in np.unique(ep):
                ix = np.where(ep == e)[0]
                starts += list(off + ix[: max(0, len(ix) - L + 1)])
            off += len(ep)
        self.obs = torch.as_tensor(np.concatenate(O)).to(device); self.ach = torch.as_tensor(np.concatenate(A)).float().to(device)
        self.starts = torch.as_tensor(np.array(starts)).to(device); self.L = L
        self.has_tr = all(len(v) == len(files) for v in T.values()) and len(files) > 0
        if self.has_tr:
            self.next_obs = torch.as_tensor(np.concatenate(T["next_obs"])).to(device)
            self.act = torch.as_tensor(np.concatenate(T["act"])).to(device)
            self.score = torch.as_tensor(np.concatenate(T["score"])).to(device)

    def transitions(self, b, dev, agent):
        """Expert transitions in the replay format; z = the score's tracking intent (they were playing the score)."""
        i = torch.randint(0, len(self.obs), (b,), device=self.obs.device)
        sc = self.score[i].to(dev).float().reshape(b, LOOK, N_KEYS)
        return dict(obs=self.obs[i].to(dev), next_obs=self.next_obs[i].to(dev), action=self.act[i].to(dev),
                    ach=self.ach[i].to(dev), score=sc, z=agent.track_z(sc), term=torch.zeros(b, 1, device=dev),
                    trk=torch.ones(b, 1, device=dev))

    def sample(self, b, dev):
        n = b // self.L
        s = self.starts[torch.randint(0, len(self.starts), (n,), device=self.starts.device)]
        idx = (s[:, None] + torch.arange(self.L, device=s.device)[None]).reshape(-1)
        return dict(obs=self.obs[idx].to(dev), ach=self.ach[idx].to(dev))


# ----------------------------------------------------------------------------------------------- eval
def evaluate(agent, venv, n_clips):
    """Each env holds one clip; play it once with the tracking z, deterministic actor. Returns per-clip F1."""
    st = venv.reset(); done = np.zeros(venv.n, bool); cnt = np.zeros((venv.n, 3))
    while not done.all():
        z = agent.track_z(st["score"])
        acts = agent.act(st["obs"], z, mean=True)
        outs = venv.step(acts)
        for i, o in enumerate(outs):
            if not done[i]:
                cnt[i] += o["stats"]
            if o["done"]:
                done[i] = True
        st = dict(obs=np.stack([o.get("reset_obs", o["obs"]) for o in outs]),
                  score=np.stack([o.get("reset_score", o["score"]) for o in outs]))
    f = []
    for tp, fp, fn in cnt:
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1); f.append(2 * p * r / max(p + r, 1e-9))
    return f[:n_clips]


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    a = build_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.torch_threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    clips = json.load(open(a.clips))["clips"]
    efiles = sorted(Path(a.experts).glob("*.npz"))
    eclips = [int(np.load(f)["clip"]) for f in efiles]
    # unseen eval = same rule as train_bc.py: pieces no specialist used, rng(0)
    used = {clips[i]["file"] for i in eclips}
    cand = [c for c in clips if c["file"] not in used]
    unseen = [cand[i] for i in np.random.default_rng(0).choice(len(cand), min(a.eval_unseen, len(cand)), replace=False)]
    held = {c["file"] for c in unseen}
    pool = [c for c in clips if c["file"] not in held]
    seen = [clips[i] for i in eclips]
    print(f"{len(efiles)} expert clips, train pool {len(pool)} clips, unseen eval {len(unseen)} (pieces held out)", flush=True)

    agent = Agent(a)
    if (out / "ckpt.pt").exists():
        sd = torch.load(out / "ckpt.pt", map_location=a.device); agent.load_state_dict(sd["agent"]); t0 = sd["steps"]
        print("resumed at", t0)
    else:
        t0 = 0
    experts = Experts(efiles, a.seq, a.buffer_device)
    rb = Replay(a.buffer, a.z_dim, a.buffer_device)
    rng = np.random.default_rng(a.seed)
    venv = VecPianoEnv([pool] * a.envs, seed=a.seed)
    ev = VecPianoEnv([[c] for c in seen + unseen], seed=10_000)
    st = venv.reset(); n = venv.n
    track = rng.random(n) < a.track_prob
    zfree = agent.sample_z(n); zage = np.zeros(n, int)
    upd_every = a.update_every * n; n_upd = max(1, int(round(a.utd * upd_every)))
    logf = open(out / "progress.csv", "a", newline=""); log = csv.writer(logf)
    if t0 == 0:
        log.writerow(["steps", "minutes", "f1_seen", "f1_unseen", "train_f1_track", "fb", "orth", "q_fb", "disc_loss", "disc_r", "key_r"])
    start = time.time(); t = t0; mets = []; tr_cnt = np.zeros(3)
    next_eval = (t0 // a.eval_every + 1) * a.eval_every if t0 else 0; next_save = t0 + a.save_every
    while t < a.steps:
        # intents for this step
        with torch.no_grad():
            refresh = zage >= a.z_every
            if refresh.any():
                k = int(refresh.sum()); zn = agent.sample_z(k)
                if rb.n > 0:  # free intents: 1/3 random, 1/3 a goal reached earlier, 1/3 a real score window
                    ix = torch.randint(0, rb.n, (k,), device=rb.dev)
                    zg = agent.project(agent.B(rb.d["ach"][ix].float().to(a.device)))
                    zs = agent.track_z(rb.d["score"][ix].float().reshape(k, LOOK, N_KEYS).cpu().numpy())
                    u = torch.rand(k, 1, device=a.device)
                    zn = torch.where(u < 1 / 3, zg, torch.where(u < 2 / 3, zs, zn))
                zfree[torch.as_tensor(np.where(refresh)[0], device=a.device)] = zn; zage[refresh] = 0
            z = torch.where(torch.as_tensor(track, device=a.device)[:, None], agent.track_z(st["score"]), zfree)
        if t - t0 < a.seed_steps:  # (also after a resume: the replay starts empty)
            acts = rng.uniform(-1, 1, (n, ACT_DIM)).astype(np.float32)
        else:
            acts = agent.act(st["obs"], z, mean=False)
        outs = venv.step(acts)
        rb.add(obs=st["obs"], next_obs=np.stack([o["obs"] for o in outs]), action=acts,
               ach=np.stack([o["ach"] for o in outs]), score=st["score"].reshape(n, -1),
               z=z.cpu().numpy() if rb.dev == "cpu" else z, term=np.array([[o["terminated"]] for o in outs], np.float32), trk=track.astype(np.float32)[:, None].copy())
        for i, o in enumerate(outs):
            if track[i]:
                tr_cnt += o["stats"]
            if o["done"]:
                track[i] = rng.random() < a.track_prob; zage[i] = a.z_every
        zage += 1
        st = dict(obs=np.stack([o.get("reset_obs", o["obs"]) for o in outs]),
                  score=np.stack([o.get("reset_score", o["score"]) for o in outs]))
        t += n
        if t - t0 >= a.seed_steps and (t // n) % a.update_every == 0:
            for _ in range(n_upd):
                k = int(a.batch * a.mix_expert) if experts.has_tr else 0
                tb = rb.sample(a.batch - k, a.device)
                if k:
                    ex = experts.transitions(k, a.device, agent)
                    tb = {key: torch.cat([tb[key], ex[key]]) for key in tb}
                mets.append(agent.update(tb, experts.sample(a.batch, a.device)))
        if t >= next_eval:
            f = evaluate(agent, ev, len(seen) + len(unseen))
            fs, fu = float(np.mean(f[:len(seen)])), float(np.mean(f[len(seen):]))
            tp, fp, fn = tr_cnt; p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1); ftr = 2 * p * r / max(p + r, 1e-9)
            mm = {k: float(torch.stack([x[k] for x in mets if k in x]).mean()) if any(k in x for x in mets) else float("nan")
                  for k in ("fb", "orth", "q_fb", "disc_loss", "disc_r", "key_r")}
            row = [t, round((time.time() - start) / 60, 1), round(fs, 4), round(fu, 4), round(float(ftr), 4)] + [round(mm[k], 4) for k in mm]
            log.writerow(row); logf.flush()
            print(dict(zip(["steps", "min", "f1_seen", "f1_unseen", "f1_train_track"], row[:5])), mm,
                  "seen", [round(float(x), 3) for x in f[:len(seen)]], "unseen", [round(float(x), 3) for x in f[len(seen):]], flush=True)
            mets = []; tr_cnt[:] = 0; next_eval += a.eval_every
        if t >= next_save or t >= a.steps:
            torch.save(dict(agent=agent.state_dict(), steps=t), out / "ckpt.pt"); next_save += a.save_every
    venv.close(); ev.close()


if __name__ == "__main__":
    main()
