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
import argparse, copy, csv, json, math, shutil, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as Fn
from torch import autograd

from fb import nets
from fb.piano_env import N_KEYS, LOOK, OBS_DIM, VecPianoEnv, keys_onoff as piano_keys_onoff

ACT_DIM = 45


# ----------------------------------------------------------------------------------------------- config
def cfg_ns(**kw):
    return argparse.Namespace(**kw)


def build_args(argv=None):
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--clips", required=True); A("--out", required=True)
    A("--experts", required=True, help="comma-separated dirs of expert .npz (SAC recordings and/or kinematic human data)")
    A("--human-midi", default="", help="comma-separated dirs of human takes (Shadow npz + posture.tsv): their notes become extra practice pieces (rollouts only; D / experts unchanged)")
    A("--human-frac", type=float, default=0.3, help="fraction of the rollout envs that play the human pieces (with --human-midi)")
    A("--disc-relative", action="store_true", help="D sees only hand shape: finger joints, their change, palm-frame fingertips (fb/hand_fk.py); no keys, wrist, forearm, actions")
    A("--human-balance", type=float, default=-1.0, help="fraction of D's expert samples from human (action-free) files; <0 = uniform over all expert frames")
    A("--d-exclude", default="", help="comma-separated expert dirs (subset of --experts) used only as action transitions in FB batches, never as D expert samples")
    A("--disc-kin", action="store_true", help="discriminator sees only what kinematic (human) data has: no previous action, no sustain, keys as pressed / not pressed")
    A("--envs", type=int, default=64); A("--steps", type=int, default=30_000_000)
    A("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    A("--buffer", type=int, default=2_000_000); A("--buffer-device", default="cpu")
    A("--seed-steps", type=int, default=50_000); A("--update-every", type=int, default=10, help="env steps per env between update bursts")
    A("--utd", type=float, default=0.1, help="gradient updates per env step")
    A("--z-dim", type=int, default=256); A("--hidden", type=int, default=1024); A("--layers", type=int, default=2)
    A("--batch", type=int, default=1024); A("--discount", type=float, default=0.9)
    A("--seq", type=int, default=8, help="L: score / expert frames averaged into one z"); A("--lam", type=float, default=0.8)
    A("--obs-score", type=int, default=2, help="K: the next K score frames are also given to pi/F/Q/D (immediate target)")
    A("--lr-f", type=float, default=1e-4); A("--lr-b", type=float, default=1e-5); A("--lr-actor", type=float, default=1e-4)
    A("--lr-critic", type=float, default=1e-4); A("--lr-disc", type=float, default=1e-5)
    A("--ortho", type=float, default=100.0); A("--q-loss", type=float, default=0.1)
    A("--reg", type=float, default=0.01, help="weight of the discriminator critic in the actor loss (0 = pure FB)")
    A("--aux", type=float, default=0.0, help="weight of a direct key-reward critic, used on samples whose z is the score's tracking z")
    A("--ratio-goal", type=float, default=0.1); A("--ratio-expert", type=float, default=0.2)
    A("--ratio-score", type=float, default=0.5); A("--relabel", type=float, default=0.8)
    A("--mix-expert", type=float, default=0.1, help="fraction of each FB batch taken from the expert transitions")
    A("--keys-onoff", action="store_true", help="key block of every obs (env, experts) = on/off as MIDI gives it, not the continuous key depth")
    A("--obs-delay-max", type=int, default=0, help="training envs: per episode the policy's obs is U{0..N} control steps old (eval stays undelayed)")
    A("--act-delay-max", type=int, default=0, help="training envs: per episode actions reach the robot U{0..N} control steps late")
    A("--act-only-mix", type=float, default=0, help="separate batch share for the --d-exclude (act_only) transitions, on top of --mix-expert (which then draws only from the other action files); 0 = off (act_only rows come out of --mix-expert)")
    A("--act-only-decay", type=float, default=0, help="warm start: the --d-exclude (act_only) share of the expert transitions starts at its frame share and falls linearly to 0 at this many env steps (0 = no decay, pooled sampling)")
    A("--track-prob", type=float, default=0.7, help="fraction of rollout episodes driven by the score's tracking z")
    A("--z-every", type=int, default=40, help="free episodes: steps between new z")
    A("--actor-std", type=float, default=0.2); A("--stddev-clip", type=float, default=0.3)
    A("--tau-fb", type=float, default=0.01); A("--tau-critic", type=float, default=0.005)
    A("--pess-fb", type=float, default=0.0); A("--pess-actor", type=float, default=0.5); A("--pess-critic", type=float, default=0.5)
    A("--eval-every", type=int, default=500_000); A("--eval-unseen", type=int, default=10)
    A("--eval-seen", type=int, default=12, help="seen-piece eval: the first N expert clips (in --experts order), so many planner demos do not swell eval")
    A("--eval-clips", default="", help="fixed held-out eval set (fb/make_eval_set.py json); its pieces are removed from the training pool")
    A("--eval-envs", type=int, default=14, help="eval workers (clips are played in turn)")
    A("--rollout-every", type=int, default=5_000_000, help="save the eval rollouts (hand state, keys) every this many steps")
    A("--profile-every", type=int, default=100_000, help="write a wall-time breakdown to profile.csv every this many steps")
    A("--save-every", type=int, default=1_000_000); A("--seed", type=int, default=0)
    A("--torch-threads", type=int, default=8)
    A("--compile", action="store_true", help="torch.compile the F / B / actor / critic forwards (not D: its gradient penalty needs double backward)")
    A("--amp", default="none", choices=["none", "bf16"], help="bf16 autocast inside the network forwards; losses, FK, solves stay fp32")
    A("--graph", action="store_true", help="capture fixed-shape gradient updates in one CUDA graph (CUDA, fp32 only)")
    A("--tf32", action="store_true", help="allow TF32 for fp32 matmuls on CUDA")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------------- agent
class Agent:
    def __init__(self, a):
        self.a, d, dev = a, a.z_dim, a.device
        fcfg = cfg_ns(hidden_dim=a.hidden, model="simple", hidden_layers=a.layers, embedding_layers=2,
                      num_parallel=2, ensemble_mode="batch")
        acfg = cfg_ns(hidden_dim=a.hidden, model="simple", hidden_layers=a.layers, embedding_layers=2)
        self.K = a.obs_score; IN = OBS_DIM + self.K * N_KEYS
        self.B = nets.build_backward(N_KEYS, d, cfg_ns(hidden_dim=256, hidden_layers=1, norm=True)).to(dev)
        self.F = nets.build_forward(IN, d, ACT_DIM, fcfg).to(dev)
        self.pi = nets.build_actor(IN, d, ACT_DIM, acfg).to(dev)
        self.Q = nets.build_forward(IN, d, ACT_DIM, fcfg, output_dim=1).to(dev)
        # D sees the full input, or (--disc-kin) only what kinematic recordings also have: no previous action
        # (cols 223..267), no sustain (col 192, always 0 there), and key state (cols 104..191) turned into the binary
        # activation (recordings only know pressed / not pressed). Joint deltas are recomputed from consecutive frames.
        dsel = torch.ones(IN, dtype=torch.bool)
        if a.disc_kin:
            dsel[OBS_DIM - ACT_DIM:OBS_DIM] = False; dsel[192] = False
        self.dsel = dsel.to(dev); self.dsel_i = dsel.nonzero().squeeze(1).to(dev)   # index form: no host sync (CUDA graphs)
        # piano activation rule: key within 0.5 deg of full travel -> normalised state >= 1 - 0.5deg / max angle
        blk = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1]
        mx = torch.tensor([math.atan(0.008 / 0.09) if blk[k % 12] else math.atan(0.01 / 0.15) for k in range(N_KEYS)])
        self.key_thr = (1 - 0.00872665 / mx - 1e-5).to(dev)
        # --disc-relative: D sees only hand shape, independent of where the hand is (fb/hand_fk.py): finger joints,
        # their change, palm-frame fingertips / palm width and their change. No keys, score, wrist, forearm, actions.
        self.fk = None; d_dim = int(dsel.sum())
        if a.disc_relative:
            from fb.hand_fk import HandFK, N_FEAT
            self.fk = HandFK.from_env(dev); d_dim = N_FEAT
            self.dnorm = torch.nn.BatchNorm1d(N_FEAT, affine=False, momentum=0.01).to(dev)
        self.D = nets.build_discriminator(d_dim, d, cfg_ns(hidden_dim=1024, hidden_layers=3)).to(dev)
        self.QA = nets.build_forward(IN, d, ACT_DIM, fcfg, output_dim=1).to(dev)
        for m in (self.B, self.F, self.pi, self.Q, self.D, self.QA):
            m.apply(nets.weight_init)
        # running normalisation of the continuous inputs only: key state / sustain (cols 104..192) are 0..1 and
        # rarely active, so dividing by their tiny std would make huge spikes; score frames are binary as well
        cont = torch.ones(OBS_DIM, dtype=torch.bool); cont[104:193] = False
        self.cont = cont.to(dev); self.cont_i = cont.nonzero().squeeze(1).to(dev)
        self.norm = torch.nn.BatchNorm1d(int(cont.sum()), affine=False, momentum=0.01).to(dev)
        self.Bt, self.Ft, self.Qt, self.QAt = (copy.deepcopy(x) for x in (self.B, self.F, self.Q, self.QA))
        cap = bool(getattr(a, "graph", False))
        self.opt = dict(F=torch.optim.Adam(self.F.parameters(), lr=a.lr_f, capturable=cap), B=torch.optim.Adam(self.B.parameters(), lr=a.lr_b, capturable=cap),
                        pi=torch.optim.Adam(self.pi.parameters(), lr=a.lr_actor, capturable=cap), Q=torch.optim.Adam(self.Q.parameters(), lr=a.lr_critic, capturable=cap),
                        D=torch.optim.Adam(self.D.parameters(), lr=a.lr_disc, capturable=cap), QA=torch.optim.Adam(self.QA.parameters(), lr=a.lr_critic, capturable=cap))
        n = a.batch
        self.off = 1 - torch.eye(n, device=dev); self.off_sum = self.off.sum()
        w = torch.tensor([a.lam ** k for k in range(a.seq)], device=dev)
        self.win_w = w / w.sum()
        self.z_ratios = torch.tensor([a.ratio_goal, a.ratio_expert, a.ratio_score,
                                      max(0.0, 1 - a.ratio_goal - a.ratio_expert - a.ratio_score)], device=dev)
        # multinomial normalizes its weights; retain that behavior even for user-supplied ratios summing above one.
        self.z_cum = (self.z_ratios / self.z_ratios.sum()).cumsum(0)
        self._speed()

    def _speed(self):
        """--amp / --compile: patch the forwards in place (state_dict keys unchanged). Every patched forward returns
        fp32, so all loss arithmetic stays fp32."""
        a = self.a
        if a.amp == "none" and not a.compile:
            return
        dt = "cuda" if str(a.device).startswith("cuda") else "cpu"

        def wrap(obj, name, comp):
            fn = getattr(obj, name)
            if comp:
                fn = torch.compile(fn, dynamic=False)
            if a.amp == "bf16":
                inner = fn

                def fn(*x, **k):
                    with torch.autocast(dt, dtype=torch.bfloat16):
                        out = inner(*x, **k)
                    return out.float()
            setattr(obj, name, fn)
        for m in (self.F, self.B, self.Q, self.QA, self.Ft, self.Bt, self.Qt, self.QAt):
            wrap(m, "forward", a.compile)
        for m in (self.pi.embed_z, self.pi.embed_s, self.pi.policy):
            wrap(m, "forward", a.compile)
        wrap(self.D, "compute_logits", False)

    def set_capturable_adam(self):
        """Make existing Adam state graph-safe (used before the first graph capture)."""
        for opt in self.opt.values():
            for group in opt.param_groups:
                group["capturable"] = True
            for p, state in opt.state.items():
                if "step" in state and torch.is_tensor(state["step"]):
                    state["step"] = state["step"].to(p.device)

    def d_norm(self, f, update=False):
        """--disc-relative D input: running-normalised hand-shape features (fb/hand_fk.py)."""
        if update:
            self.dnorm.train(); self.dnorm(f)
        self.dnorm.eval()
        return self.dnorm(f).clamp(-10, 10)

    def d_in(self, x):
        """discriminator input from a network input row (see dsel)."""
        if self.a.disc_kin:
            x = x.clone(); x[:, 104:192] = (x[:, 104:192] >= self.key_thr).float()
        return x[:, self.dsel_i]

    # --- z helpers
    def project(self, z):
        return math.sqrt(z.shape[-1]) * Fn.normalize(z, dim=-1)

    def sample_z(self, n, eps=None):
        return self.project(torch.randn(n, self.a.z_dim, device=self.a.device) if eps is None else eps)

    def draw_noise(self, n, n_online):
        """All stochastic inputs consumed by one fixed-shape update."""
        d, dev = self.a.z_dim, self.a.device
        out = dict(z=torch.randn(n, d, device=dev), src=torch.rand(n, 1, device=dev),
                   perm=torch.rand(n, device=dev).argsort(), ez=torch.randint(0, n, (n,), device=dev),
                   rel=torch.rand(n, 1, device=dev), na=torch.randn(n, ACT_DIM, device=dev),
                   pa=torch.randn(n, ACT_DIM, device=dev))
        if self.a.reg > 0:
            out.update(j=torch.randint(0, n, (n_online,), device=dev), al=torch.rand(n_online, 1, device=dev))
        if self.a.aux > 0:
            out["nax"] = torch.randn(n, ACT_DIM, device=dev)
        return out

    @torch.no_grad()
    def track_z(self, score):
        """score: (n, LOOK, 88) -> tracking intent from the first L frames."""
        s = torch.as_tensor(score[:, :self.a.seq], dtype=torch.float32, device=self.a.device)
        b = self.B(s.reshape(-1, N_KEYS)).reshape(s.shape[0], self.a.seq, -1)
        return self.project((b * self.win_w[None, :, None]).sum(1))

    def normalize(self, x, update=False):
        """x: (n, OBS_DIM) raw obs -> normalised continuous part, raw key part."""
        xc = x[:, self.cont_i]
        if update:
            self.norm.train(); self.norm(xc)
        self.norm.eval()
        with torch.no_grad():
            out = x.clone(); out[:, self.cont_i] = self.norm(xc).clamp(-10, 10)
            return out

    def inp(self, obs, score, update=False):
        """network input: normalised obs + the first K score frames (what must sound now / next)."""
        o = self.normalize(torch.as_tensor(obs, dtype=torch.float32, device=self.a.device), update)
        if self.K == 0:
            return o
        sc = torch.as_tensor(score, dtype=torch.float32, device=self.a.device)[:, :self.K].reshape(o.shape[0], -1)
        return torch.cat([o, sc], 1)

    @torch.no_grad()
    def act(self, obs, score, z, mean=True):
        o = self.inp(obs, score)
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
    def update(self, tb, eb, n_online, noise=None):
        """tb: transitions (first n_online from the replay, the rest expert transitions); eb: expert states with
        the window of keys the expert reached from there on (future window, same timing as the tracking z)."""
        a = self.a
        if noise is None:
            noise = self.draw_noise(tb["obs"].shape[0], n_online)
        score, nscore = tb["score"], tb["next_score"]
        obs = self.inp(tb["obs"], score, update=True); nobs = self.inp(tb["next_obs"], nscore, update=True)
        act, nach = tb["action"], tb["ach"]
        disc = a.discount * (1 - tb["term"])
        eobs = self.inp(eb["obs"], eb["score"]); L = a.seq
        with torch.no_grad():
            be = self.B(eb["ach"].reshape(-1, N_KEYS)).reshape(-1, L, a.z_dim)
            ez = self.project((be * self.win_w[None, :, None]).sum(1))
            # z stored at collection time came from an older B: tracking intents are recomputed with the current B
            z_roll = torch.where(tb["trk"] > 0.5, self.track_z(score), tb["z"])
        m = {}
        # discriminator: expert (obs, z_expert) vs online replay only (expert transitions mixed into tb are not negatives)
        if a.reg > 0:
            on_o, on_z = obs[:n_online], z_roll[:n_online]
            j = noise["j"].remainder(eobs.shape[0])
            ezz = ez[j]
            if self.fk is not None:
                with torch.no_grad():   # one FK pass per update: expert rows, then the whole transition batch
                    fa = self.fk.features(torch.cat([eb["obs"][j], tb["obs"]])); fe, ft = fa[:n_online], fa[n_online:]
                    self.d_norm(torch.cat([fe, ft[:n_online]]), update=True)
                    eo, on_o = self.d_norm(fe), self.d_norm(ft[:n_online])
            else:
                eo, on_o = self.d_in(eobs[j]), self.d_in(on_o)
            el = self.D.compute_logits(eo, ezz); ul = self.D.compute_logits(on_o, on_z)
            dl = (-Fn.logsigmoid(el) + Fn.softplus(ul)).mean()
            al = noise["al"]
            xi = (al * eo + (1 - al) * on_o).requires_grad_(True); zi = (al * ezz + (1 - al) * on_z).requires_grad_(True)
            g = autograd.grad(self.D.compute_logits(xi, zi).sum(), [xi, zi], create_graph=True)
            gp = ((torch.cat(g, 1).norm(2, dim=1) - 1) ** 2).mean()
            self.opt["D"].zero_grad(set_to_none=True); (dl + 10.0 * gp).backward(); self.opt["D"].step()
            m["disc_loss"] = dl.detach()
        # z for this batch: goal / expert window / own score window / random, relabel a fraction
        with torch.no_grad():
            n = obs.shape[0]
            z = self.sample_z(n, noise["z"])
            src = (noise["src"] >= self.z_cum).sum(1, keepdim=True)
            zg = self.project(self.B(nach[noise["perm"]]))
            zs = self.track_z(score)
            z = torch.where(src == 0, zg, z); z = torch.where(src == 1, ez[noise["ez"].remainder(ez.shape[0])], z)
            z = torch.where(src == 2, zs, z)
            rel = noise["rel"] < a.relabel
            z = torch.where(rel, z, z_roll)
            on_score = torch.where(rel, src == 2, tb["trk"] > 0.5).float()  # z = tracking z of this score
        # FB
        with torch.no_grad():
            na = self.pi(nobs, z, a.actor_std).sample(clip=a.stddev_clip, eps=noise["na"])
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
                # binary key goals repeat a lot (e.g. silence): cov can be near singular -> ridge + solve
                cov = Bm.T @ Bm / Bm.shape[0] + 1e-2 * torch.eye(Bm.shape[1], device=Bm.device)
                ir = (torch.linalg.solve_ex(cov, Bm.T, check_errors=False)[0].T * z).sum(-1)
                tq = ir + disc.squeeze(-1) * nq
            q = 0.5 * Fs.shape[0] * Fn.mse_loss((Fs * z).sum(-1), tq.expand(Fs.shape[0], -1))
            loss = loss + a.q_loss * q
        self.opt["F"].zero_grad(set_to_none=True); self.opt["B"].zero_grad(set_to_none=True)
        loss.backward(); self.opt["F"].step(); self.opt["B"].step()
        m.update(fb=fb.detach(), orth=orth.detach())
        # discriminator critic
        if a.reg > 0:
            with torch.no_grad():
                s = torch.sigmoid(self.D.compute_logits(self.d_norm(ft) if self.fk is not None else self.d_in(obs), z)).clamp(1e-7, 1 - 1e-7)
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
                zn = self.track_z(nscore)  # the tracking intent moves on with the score
                nax = self.pi(nobs, zn, a.actor_std).sample(clip=a.stddev_clip, eps=noise["nax"])
                nva = self.unc(self.QAt(nobs, zn, nax), a.pess_critic)
                tqa = rk[:, None] + disc * nva
            QAs = self.QA(obs, z, act)
            w = on_score[None].expand(QAs.shape[0], -1, -1)
            qal = 0.5 * QAs.shape[0] * ((QAs - tqa.expand(QAs.shape[0], -1, -1)).pow(2) * w).sum() / w.sum().clamp(min=1)
            self.opt["QA"].zero_grad(set_to_none=True); qal.backward(); self.opt["QA"].step()
            m["key_r"] = (rk[:, None] * on_score).sum() / on_score.sum().clamp(min=1)
        # actor
        pa = self.pi(obs, z, a.actor_std).sample(clip=a.stddev_clip, eps=noise["pa"])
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
        ks = ("B", "F", "pi", "Q", "D", "QA", "norm", "Bt", "Ft", "Qt", "QAt") + (("dnorm",) if self.fk is not None else ())
        return {k: getattr(self, k).state_dict() for k in ks}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            getattr(self, k).load_state_dict(v)
        if "Bt" not in sd:  # old checkpoints: targets start from the loaded nets
            assert self.a.amp == "none" and not self.a.compile, "old checkpoint + --amp/--compile: targets would share patched forwards"
            self.Bt, self.Ft, self.Qt, self.QAt = (copy.deepcopy(x) for x in (self.B, self.F, self.Q, self.QA))


# ----------------------------------------------------------------------------------------------- buffers
class Replay:
    SPEC = dict(obs=(OBS_DIM, torch.float32), next_obs=(OBS_DIM, torch.float32), action=(ACT_DIM, torch.float32),
                ach=(N_KEYS, torch.uint8), score=(LOOK * N_KEYS, torch.uint8), next_score=(LOOK * N_KEYS, torch.uint8), z=(None, torch.float32), term=(1, torch.float32), trk=(1, torch.float32))

    def __init__(self, cap, z_dim, device):
        self.cap, self.n, self.i, self.dev = cap, 0, 0, device
        self.d = {k: torch.zeros(cap, dim or z_dim, dtype=t, device=device) for k, (dim, t) in self.SPEC.items()}

    def add(self, **kw):
        k = len(kw["obs"]); idx = (torch.arange(k) + self.i) % self.cap
        for key, v in kw.items():
            v = v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))   # z may already be a (GPU) tensor
            self.d[key][idx.to(self.dev)] = v.reshape(k, -1).to(self.dev, self.d[key].dtype)
        self.i = (self.i + k) % self.cap; self.n = min(self.n + k, self.cap)

    def sample(self, b, dev):
        idx = torch.randint(0, self.n, (b,), device=self.dev)
        out = {k: v[idx].to(dev, non_blocking=True) for k, v in self.d.items()}
        out["ach"] = out["ach"].float()
        for k in ("score", "next_score"):
            out[k] = out[k].float().reshape(b, LOOK, N_KEYS)
        return out


class Experts:
    """Expert data for CPR (and, when it has actions, for mixing into FB batches).

    Two file kinds, both .npz with per-step rows and an episode id `ep` (steps at 20 Hz, consecutive within an episode):
      * SAC recordings (fb/record_expert.py): obs, act, score, next_obs, [next_score], ach, clip.
      * kinematic recordings (e.g. human playing retargeted to the robot): no actions. Required:
          obs  (N, 223 or 268): [joint pos 52 | (joint pos - previous frame's) * 10, 52 (0 on an episode's first
                frame) | key state 0..1, 88 | sustain 1 | fingertip xyz 30, sim world frame, rh th..lf then lh] -
                the first 223 columns of the robot obs; prev-action columns, if present, are ignored with --disc-kin
          ach  (N, 88): keys sounding at the end of that step (0/1)
        optional: score (N, 11, 88) targets from the score/MIDI; if absent it is taken from what was played:
                  score[t, k] = ach[t + k] (zero past the episode end).
      Kinematic data needs --disc-kin (D must not look at actions they do not have).
    A dir's posture.tsv, if present, removes its wrong-posture takes (see expert_files).
    """

    def __init__(self, files, L, device, human_balance=-1.0, d_skip_dirs=(), keys_onoff=False):
        d_skip = {Path(x).resolve() for x in d_skip_dirs}
        O, A, S, starts, src = [], [], [], [], []; off = 0; self.audit = []
        T = {k: [] for k in ("idx", "next_obs", "next_score", "act", "ao")}
        for f in files:
            d = np.load(f); ep = d["ep"]; n = len(ep)
            obs = d["obs"].astype(np.float32)
            if obs.shape[1] == OBS_DIM - ACT_DIM:
                obs = np.concatenate([obs, np.zeros((n, ACT_DIM), np.float32)], 1)
            assert obs.shape[1] == OBS_DIM, f"{f}: obs has {obs.shape[1]} columns"
            if keys_onoff:
                obs = piano_keys_onoff(obs)
            ach = d["ach"].astype(np.float32)
            last = np.r_[ep[1:] != ep[:-1], True]  # last step of each episode
            if "score" in d.files:
                sc = d["score"].reshape(n, LOOK, N_KEYS).astype(np.uint8)
            else:
                sc = np.zeros((n, LOOK, N_KEYS), np.uint8)
                for e in np.unique(ep):
                    ix = np.where(ep == e)[0]; m = len(ix)
                    for k in range(min(LOOK, m)):  # frame k at step t = keys sounding after step t + k
                        sc[ix[: m - k], k] = ach[ix[k:]] > 0.5
            O.append(obs); A.append(ach); S.append(sc)
            if "act" in d.files:  # transitions usable inside FB batches
                ns = d["next_score"].reshape(n, LOOK, N_KEYS) if "next_score" in d.files else None
                if ns is None:
                    ns = np.zeros_like(sc); ns[:-1] = sc[1:]
                    ns[last, :-1] = sc[last, 1:]; ns[last, -1] = 0  # episode end: the window just moves on
                T["idx"].append(off + np.arange(n)); T["next_obs"].append(piano_keys_onoff(d["next_obs"]) if keys_onoff else d["next_obs"].astype(np.float32))
                T["next_score"].append(ns.astype(np.uint8)); T["act"].append(d["act"].astype(np.float32))
            human = "act" not in d.files; n0 = len(starts)
            d_only = Path(f).resolve().parent in d_skip   # --d-exclude: action transitions only, never a D expert sample
            if "act" in d.files:
                T["ao"].append(np.full(n, d_only))
            assert not (d_only and human), f"{f}: --d-exclude needs action-labelled files"
            for e in ([] if d_only else np.unique(ep)):
                ix = np.where(ep == e)[0]
                starts += list(off + ix[: max(0, len(ix) - L + 1)])  # windows that stay inside the episode
            src += [int(human)] * (len(starts) - n0)
            self.audit.append(dict(file=str(f), source="human" if human else ("act_only" if d_only else "sac"), frames=int(n),
                                   windows=len(starts) - n0))
            off += n
        t = lambda x, dt: torch.as_tensor(np.concatenate(x)).to(dt).to(device)
        self.obs, self.ach, self.score = t(O, torch.float32), t(A, torch.float32), t(S, torch.uint8)
        self.starts = torch.as_tensor(np.array(starts)).to(device); self.L = L
        src = np.array(src)
        # source-balanced D sampling: a fixed share of expert windows from human files, the rest from SAC files
        self.pools = None
        if human_balance >= 0 and 0 < src.sum() < len(src):
            self.pools = (torch.as_tensor(np.array(starts)[src == 0]).to(device), torch.as_tensor(np.array(starts)[src == 1]).to(device))
            self.n_h = lambda b: int(round(b * human_balance))
        self.source_windows = dict(sac=int((src == 0).sum()), human=int((src == 1).sum()))
        self.has_tr = len(T["idx"]) > 0
        if self.has_tr:
            self.tr_idx = t(T["idx"], torch.long); self.next_obs = t(T["next_obs"], torch.float32)
            self.next_score = t(T["next_score"], torch.uint8); self.act = t(T["act"], torch.float32)
            ao = np.concatenate(T["ao"]); self.ao_share = float(ao.mean())
            dv = self.tr_idx.device; self.tr_pools = (torch.as_tensor(np.where(~ao)[0]).to(dv), torch.as_tensor(np.where(ao)[0]).to(dv))

    def transitions(self, b, dev, agent, ao_frac=None):
        """Expert transitions (action-labelled files only) in the replay format; z = the score's tracking intent.
        ao_frac: share drawn from the act_only (--d-exclude) files, the rest from the other action-labelled files; None = pooled."""
        if ao_frac is None or not (0 < self.ao_share < 1):
            j = torch.randint(0, len(self.tr_idx), (b,), device=self.tr_idx.device)
        else:
            na = int(round(b * ao_frac)); ps, pa = self.tr_pools
            j = torch.cat([ps[torch.randint(0, len(ps), (b - na,), device=ps.device)], pa[torch.randint(0, len(pa), (na,), device=pa.device)]])
        i = self.tr_idx[j]
        sc = self.score[i].to(dev).float()
        return dict(obs=self.obs[i].to(dev), next_obs=self.next_obs[j].to(dev), action=self.act[j].to(dev),
                    ach=self.ach[i].to(dev), score=sc, next_score=self.next_score[j].to(dev).float(), z=agent.track_z(sc),
                    term=torch.zeros(b, 1, device=dev), trk=torch.ones(b, 1, device=dev))

    def sample(self, b, dev):
        """b expert states, each with the keys the expert reached over the next L steps (future window, like
        the tracking intent built from the score at that state)."""
        if self.pools is None:
            s = self.starts[torch.randint(0, len(self.starts), (b,), device=self.starts.device)]
        else:
            nh = self.n_h(b); ps, ph = self.pools
            s = torch.cat([ps[torch.randint(0, len(ps), (b - nh,), device=ps.device)],
                           ph[torch.randint(0, len(ph), (nh,), device=ph.device)]])
        idx = s[:, None] + torch.arange(self.L, device=s.device)[None]
        return dict(obs=self.obs[s].to(dev), score=self.score[s].to(dev).float(), ach=self.ach[idx].to(dev))


def expert_batch(experts, batch, mix_expert, act_only_mix, t, act_only_decay, dev, agent):
    """Draw expert transitions, with an optional fixed act_only share separate from SAC experts."""
    if act_only_mix == 0:
        k = int(batch * mix_expert) if experts.has_tr else 0
        aof = experts.ao_share * max(0.0, 1 - t / act_only_decay) if act_only_decay > 0 else None
        return (experts.transitions(k, dev, agent, aof) if k else None), k
    assert act_only_decay == 0, "--act-only-mix requires --act-only-decay 0"
    assert experts.has_tr and 0 < experts.ao_share < 1, "--act-only-mix requires both --d-exclude (act_only) and other action-labelled expert transitions"
    ks, ka = int(batch * mix_expert), int(batch * act_only_mix)
    sac = experts.transitions(ks, dev, agent, 0.0) if ks else None
    act_only = experts.transitions(ka, dev, agent, 1.0) if ka else None
    if sac is None:
        return act_only, ka
    if act_only is None:
        return sac, ks
    return {key: torch.cat([sac[key], act_only[key]]) for key in sac}, ks + ka


# ----------------------------------------------------------------------------------------------- eval
def evaluate(agent, venv, clips, keep=False):
    """Play every clip once with its tracking z, deterministic actor; the eval envs take the clips in turn.
    Returns per-clip F1 (clips order) and, with keep, per-clip rollouts (hand obs cols 0:104, keys reached, target)."""
    n = venv.n; lists = [list(range(i, len(clips), n)) for i in range(n)]
    venv.set_eval([[clips[k] for k in l] for l in lists]); st = venv.reset()
    k = [0] * n; cnt = np.zeros((len(clips), 3)); roll = {c: dict(obs=[], ach=[], want=[]) for c in range(len(clips))}
    while any(k[i] < len(lists[i]) for i in range(n)):
        z = agent.track_z(st["score"])
        acts = agent.act(st["obs"], st["score"], z, mean=True)
        outs = venv.step(acts)
        for i, o in enumerate(outs):
            if k[i] >= len(lists[i]):
                continue
            c = lists[i][k[i]]; cnt[c] += o["stats"]
            if keep:
                roll[c]["obs"].append(st["obs"][i][:104].astype(np.float16)); roll[c]["ach"].append(o["ach"] > 0.5)
                roll[c]["want"].append(st["score"][i][0] > 0.5)
            if o["done"]:
                k[i] += 1
        st = dict(obs=np.stack([o.get("reset_obs", o["obs"]) for o in outs]),
                  score=np.stack([o.get("reset_score", o["score"]) for o in outs]))
    f = []
    for tp, fp, fn in cnt:
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1); f.append(2 * p * r / max(p + r, 1e-9))
    return np.array(f), (roll if keep else None)


def boot_ci(x, n=2000, seed=0):
    """95% bootstrap interval of the mean over segments."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


class Profile:
    """wall time split into exclusive parts (env step / reset / IPC, replay add + sample / H2D, update (CUDA-synced),
    eval, other) plus CPU-quota use and GPU utilisation, one row per --profile-every steps."""

    def __init__(self, path, dev):
        self.f = open(path, "a", newline=""); self.w = csv.writer(self.f); self.dev = dev
        if self.f.tell() == 0:
            self.w.writerow(["steps", "wall_s", "env_s", "replay_s", "update_s", "eval_s", "other_s", "transitions",
                             "updates", "updates_per_transition", "cpu_cores_used", "cpu_quota_cores", "cpu_quota_use",
                             "gpu_util_mean", "gpu_mem_gb"])
        self.reset(); self.quota = self._quota()

    def reset(self):
        self.t = dict(env=0.0, replay=0.0, update=0.0, eval=0.0); self.trans = 0; self.upd = 0; self.gu = []
        self.w0 = time.time(); self.cpu0 = self._cpu()

    @staticmethod
    def _cpu():
        try:
            for l in open("/sys/fs/cgroup/cpu.stat"):
                if l.startswith("usage_usec"):
                    return int(l.split()[1]) / 1e6
        except OSError:
            pass
        return float("nan")

    @staticmethod
    def _quota():
        try:
            q, p = open("/sys/fs/cgroup/cpu.max").read().split()
            return float("nan") if q == "max" else int(q) / int(p)
        except (OSError, ValueError):
            return float("nan")

    def sync(self):
        if self.dev.startswith("cuda"):
            torch.cuda.synchronize()

    def gpu(self):
        if self.dev.startswith("cuda"):
            try:
                self.gu.append(torch.cuda.utilization())
            except Exception:
                pass

    def row(self, steps):
        wall = time.time() - self.w0; cpu = (self._cpu() - self.cpu0) / max(wall, 1e-9)
        other = wall - sum(self.t.values())
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if self.dev.startswith("cuda") else 0.0
        self.w.writerow([steps, round(wall, 1)] + [round(self.t[k], 1) for k in ("env", "replay", "update", "eval")]
                        + [round(other, 1), self.trans, self.upd, round(self.upd / max(self.trans, 1), 4), round(cpu, 1),
                           round(self.quota, 1), round(cpu / self.quota, 3) if self.quota == self.quota else "nan",
                           round(float(np.mean(self.gu)), 1) if self.gu else "nan", round(mem, 2)])
        self.f.flush(); self.reset()


def expert_files(dirs, dropped=None):
    """All .npz in the given dirs, minus takes a dir's posture.tsv (file, posture, posture_kind, f1; tab-separated)
    marks posture_kind == 错误 (deliberately wrong posture: must not serve as expert demos)."""
    files = []
    for dd in dirs:
        fs = sorted(Path(dd).glob("*.npz")); pt = Path(dd) / "posture.tsv"
        if pt.exists():
            rows = list(csv.DictReader(open(pt, encoding="utf-8"), delimiter="\t"))
            assert rows and "file" in rows[0] and "posture_kind" in rows[0], f"{pt}: needs columns file, posture_kind"
            kind = {Path(r["file"]).stem: r["posture_kind"].strip() for r in rows}
            unlisted = [f.name for f in fs if f.stem not in kind]
            bad = [f for f in fs if kind.get(f.stem) == "错误"]
            fs = [f for f in fs if kind.get(f.stem) != "错误"]
            if dropped is not None:
                dropped += [str(f) for f in bad]
            print(f"{dd}: posture.tsv drops {len(bad)} wrong-posture takes, keeps {len(fs)}"
                  + (f" ({len(unlisted)} not listed, kept: {unlisted[:5]})" if unlisted else ""), flush=True)
        files += fs
    assert files, f"no expert files in {dirs}"
    return files


def key_y():
    """y of each key's centre in the sim (RoboPianist piano geometry; black keys within 0.5 mm)."""
    blk = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1])[np.arange(N_KEYS) % 12] == 1
    y = -(52 * 0.0225 + 51 * 0.001) / 2 + 0.0225 / 2 + (np.cumsum(~blk) - 1) * 0.0235
    return np.where(blk, y + 0.0235 / 2, y)


def episode_notes(ach, tips_y, dt=0.05):
    """one episode: ach (m, 88) keys sounding per frame, tips_y (m, 10) fingertip y (fingering order rh th..lf,
    lh th..lf) -> (n, 4) notes [key, start s, end s, finger 0-9]; finger = fingertip nearest the key at onset."""
    ky = key_y(); a = ach > 0.5; m = len(a)
    on = a & ~np.r_[np.zeros((1, N_KEYS), bool), a[:-1]]
    notes = []
    for t in range(m):
        busy = set()
        for k in np.where(on[t])[0]:
            end = t + 1
            while end < m and a[end, k] and not on[end, k]:
                end += 1
            order = np.argsort(np.abs(tips_y[t] - ky[k]))
            fg = next((int(i) for i in order if int(i) not in busy), -1); busy.add(fg)
            notes.append((k, t * dt + 1e-3, end * dt - 1e-3, fg))  # margins: the piano roll floors starts, ceils ends
    return np.array(notes, np.float32).reshape(-1, 4)


def human_clip(f, e, d=None):
    """clip dict (seg_env format, notes inline) for episode e of human take file f (Shadow npz)."""
    d = np.load(f) if d is None else d; ix = np.where(d["ep"] == e)[0]
    notes = episode_notes(d["ach"][ix], d["obs"][ix, 193:223].reshape(-1, 10, 3)[..., 1])
    return dict(file=f"human:{Path(f).parent.name}/{Path(f).stem}/{int(e)}", t0=0.0, t1=len(ix) * 0.05,
                n_notes=len(notes), category="human", notes=notes)


def human_clips(dirs, min_notes=4):
    """Practice pieces from human recordings (Shadow-retargeted takes, see Experts' kinematic format): each 8 s
    episode becomes a clip whose notes are the take's keys (runs of `ach` frames), each note's finger = the human
    fingertip nearest to the key (in y) at its onset (obs fingertip order rh th..lf, lh th..lf = fingering 0..9).
    Wrong-posture takes are dropped (posture.tsv). Only the notes are used: no human states or actions."""
    clips = []
    for f in expert_files(dirs):
        d = np.load(f)
        for e in np.unique(d["ep"]):
            c = human_clip(f, e, d)
            if c["n_notes"] >= min_notes:
                clips.append(c)
    return clips


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    a = build_args(argv)
    if a.graph:
        assert str(a.device).startswith("cuda") and torch.cuda.is_available(), "--graph requires a CUDA device"
        assert a.amp == "none" and not a.compile, "--graph cannot be combined with --amp or --compile"
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.torch_threads)
    if a.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    clips = json.load(open(a.clips))["clips"]
    dropped = []; efiles = expert_files(a.experts.split(","), dropped)
    eclips = [int(np.load(f)["clip"]) for f in efiles if "clip" in np.load(f).files]  # PIG clips the experts played
    if any("act" not in np.load(f).files for f in efiles):
        assert a.disc_kin, "kinematic expert files (no actions) need --disc-kin"
    used = {clips[i]["file"] for i in eclips}
    if a.eval_clips:  # fixed held-out set, one segment per source piece (fb/make_eval_set.py)
        es = json.load(open(a.eval_clips)); unseen = es["clips"]
        assert not used & {c["file"] for c in unseen}, "eval pieces overlap the experts' pieces"
        shutil.copy(a.eval_clips, out / "eval_clips.json")
    else:  # unseen eval = same rule as train_bc.py: pieces no specialist used, rng(0)
        cand = [c for c in clips if c["file"] not in used]
        unseen = [cand[i] for i in np.random.default_rng(0).choice(len(cand), min(a.eval_unseen, len(cand)), replace=False)]
    held = {c["file"] for c in unseen}
    pool = [c for c in clips if c["file"] not in held]
    seen = [clips[i] for i in dict.fromkeys(eclips)][:a.eval_seen]
    print(f"{len(efiles)} expert clips, train pool {len(pool)} clips, unseen eval {len(unseen)} (pieces held out)", flush=True)

    agent = Agent(a)
    if (out / "ckpt.pt").exists():
        sd = torch.load(out / "ckpt.pt", map_location=a.device); agent.load_state_dict(sd["agent"]); t0 = sd["steps"]
        print("resumed at", t0)
    else:
        t0 = 0
    experts = Experts(efiles, a.seq, a.buffer_device, a.human_balance, [x for x in a.d_exclude.split(",") if x], keys_onoff=a.keys_onoff)
    json.dump(dict(kept=experts.audit, dropped_wrong_posture=dropped, source_windows=experts.source_windows,
                   human_balance=a.human_balance if experts.pools is not None else None), open(out / "experts.json", "w"), indent=1)
    print(f"experts: {experts.source_windows} windows, D human share "
          f"{a.human_balance if experts.pools is not None else 'uniform'}, {len(dropped)} wrong-posture takes dropped", flush=True)
    if a.disc_relative:  # D input check: finite, and scale of each feature block per expert source
        src = np.array([{"sac": 0, "human": 1}.get(x["source"], 2) for x in experts.audit for _ in range(x["frames"])])
        rs = np.random.default_rng(0); blocks = dict(q=slice(0, 22), dq=slice(22, 44), tip=slice(44, 59), dtip=slice(59, 74))
        for sv, name in ((0, "sac"), (1, "human")):
            ix = np.where(src == sv)[0]
            if len(ix) == 0:
                continue
            f = agent.fk.features(experts.obs[torch.as_tensor(rs.choice(ix, min(1000, len(ix)), replace=False))].to(a.device)).cpu()
            assert torch.isfinite(f).all(), f"non-finite D features ({name})"
            print(f"D features {name}: " + ", ".join(f"{b} mean {float(f[:, [sl.start + 74 * h + i for h in range(2) for i in range(sl.stop - sl.start)]].mean()):+.3f} "
                                                     f"sd {float(f[:, [sl.start + 74 * h + i for h in range(2) for i in range(sl.stop - sl.start)]].std()):.3f}"
                                                     for b, sl in blocks.items()), flush=True)
    rb = Replay(a.buffer, a.z_dim, a.buffer_device)
    rng = np.random.default_rng(a.seed)
    hum = human_clips(a.human_midi.split(",")) if a.human_midi else []
    n_h = int(round(a.envs * a.human_frac)) if hum else 0
    if hum:
        print(f"human pieces: {len(hum)} clips, {sum(c['n_notes'] for c in hum)} notes, played by {n_h} of {a.envs} envs", flush=True)
    deg = dict(keys_onoff=a.keys_onoff, obs_delay_max=a.obs_delay_max, act_delay_max=a.act_delay_max)
    venv = VecPianoEnv([pool] * (a.envs - n_h) + [hum] * n_h, seed=a.seed, opts=deg)
    ev = VecPianoEnv([[c] for c in (seen + unseen)[:a.eval_envs]], seed=10_000, opts=dict(keys_onoff=a.keys_onoff))
    ev_clips = seen + unseen; ns = len(seen)
    pf = Profile(out / "profile.csv", a.device); next_prof = (t0 // a.profile_every + 1) * a.profile_every
    efile = open(out / "eval_f1.csv", "a", newline=""); ew = csv.writer(efile)
    if efile.tell() == 0:
        ew.writerow(["steps", "group", "clip", "file", "t0", "f1"])
    st = venv.reset(); n = venv.n
    track = rng.random(n) < a.track_prob
    zfree = agent.sample_z(n); zage = np.zeros(n, int)
    upd_every = a.update_every * n; n_upd = max(1, int(round(a.utd * upd_every)))
    logf = open(out / "progress.csv", "a", newline=""); log = csv.writer(logf)
    if t0 == 0:
        log.writerow(["steps", "minutes", "f1_seen", "f1_unseen", "train_f1_track", "fb", "orth", "q_fb", "disc_loss", "disc_r", "key_r",
                      "f1_unseen_lo", "f1_unseen_hi", "n_unseen"])
    start = time.time(); t = t0; mets = []; tr_cnt = np.zeros(3); gupdate = None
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
            acts = agent.act(st["obs"], st["score"], z, mean=False)
        tq = time.time(); outs = venv.step(acts); pf.t["env"] += time.time() - tq; tq = time.time()
        rb.add(obs=st["obs"], next_obs=np.stack([o["obs"] for o in outs]), action=acts,
               ach=np.stack([o["ach"] for o in outs]), score=st["score"].reshape(n, -1),
               next_score=np.stack([o["score"] for o in outs]).reshape(n, -1),
               z=z.cpu().numpy() if rb.dev == "cpu" else z, term=np.array([[o["terminated"]] for o in outs], np.float32), trk=track.astype(np.float32)[:, None].copy())
        pf.t["replay"] += time.time() - tq; pf.trans += n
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
                pf.sync(); tq = time.time()
                ex, k_total = expert_batch(experts, a.batch, a.mix_expert, a.act_only_mix, t, a.act_only_decay, a.device, agent)
                tb = rb.sample(a.batch - k_total, a.device)
                if ex is not None:
                    tb = {key: torch.cat([tb[key], ex[key]]) for key in tb}
                eb = experts.sample(a.batch, a.device)
                pf.sync(); pf.t["replay"] += time.time() - tq; tq = time.time()
                if a.graph and gupdate is None:
                    from fb.graph_update import GraphedUpdate
                    gupdate = GraphedUpdate(agent, tb, eb, a.batch - k_total)
                mets.append(gupdate(tb, eb) if gupdate is not None else agent.update(tb, eb, a.batch - k_total))
                pf.gpu(); pf.sync(); pf.t["update"] += time.time() - tq; pf.upd += 1
        if t >= next_eval:
            tq = time.time()
            keep = t // a.rollout_every > (next_eval - a.eval_every) // a.rollout_every or t >= a.steps
            f, roll = evaluate(agent, ev, ev_clips, keep)
            fs, fu = float(np.mean(f[:ns])) if ns else float("nan"), float(np.mean(f[ns:]))
            lo, hi = boot_ci(f[ns:])
            for ci, (c, x) in enumerate(zip(ev_clips, f)):
                ew.writerow([t, "seen" if ci < ns else "unseen", ci, c["file"], c["t0"], round(float(x), 4)])
            efile.flush()
            if roll is not None:
                (out / "rollouts").mkdir(exist_ok=True)
                np.savez_compressed(out / "rollouts" / f"eval_{t}.npz", **{f"{g}_{ci}": np.array(roll[ci][g]) for ci in roll
                                                                          for g in ("obs", "ach", "want")},
                                    files=np.array([c["file"] for c in ev_clips]), n_seen=ns)
            tp, fp, fn = tr_cnt; p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1); ftr = 2 * p * r / max(p + r, 1e-9)
            mm = {k: float(torch.stack([x[k] for x in mets if k in x]).mean()) if any(k in x for x in mets) else float("nan")
                  for k in ("fb", "orth", "q_fb", "disc_loss", "disc_r", "key_r")}
            row = [t, round((time.time() - start) / 60, 1), round(fs, 4), round(fu, 4), round(float(ftr), 4)] + [round(mm[k], 4) for k in mm] \
                + [round(lo, 4), round(hi, 4), len(f) - ns]
            log.writerow(row); logf.flush()
            print(dict(zip(["steps", "min", "f1_seen", "f1_unseen", "f1_train_track"], row[:5])), mm,
                  "seen", [round(float(x), 3) for x in f[:ns]], "unseen", [round(float(x), 3) for x in f[ns:]], flush=True)
            mets = []; tr_cnt[:] = 0; next_eval += a.eval_every; pf.t["eval"] += time.time() - tq
        if t >= next_prof:
            pf.row(t); next_prof += a.profile_every
        if t >= next_save or t >= a.steps:
            torch.save(dict(agent=agent.state_dict(), steps=t), out / "ckpt.pt"); next_save += a.save_every
    venv.close(); ev.close()


if __name__ == "__main__":
    main()
