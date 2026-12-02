"""Train the one-controller baseline (PPO or SAC, MLP) on PIG segments; resumable.

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/train_ppo.py \
           --out runs/gate3 --cats single --steps 3e6 --envs 32
  --cats single            train only on single-finger segments (gate 3)
  --cats single,chord      mix two categories, equal weight (gate 4)
  --finger-ahead           policy also sees which finger plays which key over the 0.5 s lookahead
  --adaptive               re-weight categories each eval by (1 - F1) so weaker kinds get more practice
  --algo sac               off-policy SAC with the OmniPiano protocol settings (gamma 0.8, 256x3 MLP, batch 256);
                           --utd = gradient updates per collected step (official template: 0.25).
                           The replay buffer is saved every --buffer-every evals so a resume keeps it.
Every --eval-every steps: frame F1 per category on fixed validation segments (pieces never trained on),
written to <out>/progress.csv; full state saved to <out>/ckpt.zip. Re-running the same command resumes.
"""
import argparse, csv, json, os, random, time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
if os.environ.get("ROBOT") == "rm75":  # RM75 arms + L20 hands (ros2_ws model); see rm75_env.py
    import rm75_env as E
else:
    import seg_env as E

SEG = "controller-baseline/out/segments.json"
REWARDS = {
    # v0: the official RoboPianist/OmniPiano terms only (free "no wrong key" half kept, no extra shaping)
    "v0": {"wrong_penalty": 0.0, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0},
    "v1": {"wrong_penalty": 0.5},  # gate 2: removes the free reward for not pressing
    # v2: a correct press is worth clearly more than hovering on the key (1.5 vs ~1.8 for hovering alone,
    # on top of it), each correct new note +2, each wrong new note -2 and a wrong key -1 per step.
    "v2": {"press": 3.0, "wrong_penalty": 0.34, "onset": 2.0},
    # v3: aligned with frame F1: no free "no wrong key" half, a wrong key -0.5, plus +1 per correct key and
    # -1 per missed / wrong key each step (normalised by keys wanted)
    "v3": {"wrong_penalty": 0.5, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0, "frame": 1.0},
}
WEIGHTS = REWARDS["v1"]


def split(segs, cats, val_frac=0.1, seed=0):
    files = sorted({s["file"] for s in segs}); random.Random(seed).shuffle(files)
    val_files = set(files[: max(1, int(len(files) * val_frac))])
    tr = [s for s in segs if s["category"] in cats and s["file"] not in val_files]
    va = [s for s in segs if s["category"] in cats and s["file"] in val_files]
    return tr, va


ENV_KW = {}  # fingering / place_hands / lead, from the command line


def make(segs, rank, cw, weights, finger_ahead, env_kw):
    def f():  # settings passed explicitly: worker processes re-import this module and would see the defaults
        return Monitor(E.make_seg_env(segs, seed=1000 + rank, weights=weights, category_weights=cw,
                                      finger_ahead=finger_ahead, **env_kw))
    return f


def evaluate(model, val, per_cat=12, finger_ahead=False):
    res = {}
    for c in sorted({s["category"] for s in val}):
        pool = [s for s in val if s["category"] == c][:per_cat]
        env = E.make_seg_env(pool, seed=7, weights=WEIGHTS, sequential=True, finger_ahead=finger_ahead, **ENV_KW)
        env.reset(seed=7); env.sampler._i = 0  # the build-time reset consumed nothing we score
        tp = fp = fn = 0
        for s in pool:
            obs, _ = env.reset()
            task = E.inner_task(env); done = False
            while not done:
                want = task._goal_state[0][:-1] > 0.5
                obs, r, te, tr, _ = env.step(model.predict(obs, deterministic=True)[0]); done = te or tr
                on = np.asarray(task.piano.activation, bool)
                tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
        env.close()
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[c] = round(2 * p * r / max(p + r, 1e-9), 4)
    return res


class Progress(BaseCallback):
    def __init__(self, out, val, every, adaptive, cats, buffer_every=5, finger_ahead=False):
        super().__init__(); self.out, self.val, self.every, self.adaptive, self.cats = out, val, every, adaptive, cats
        self.buffer_every = buffer_every; self.finger_ahead = finger_ahead
        self.next = None; self.t0 = time.time()

    def _on_step(self):
        if self.next is None:
            self.next = (self.num_timesteps // self.every + 1) * self.every
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        f1 = evaluate(self.model, self.val, finger_ahead=self.finger_ahead)
        ep_r = [e["r"] for e in self.model.ep_info_buffer] if self.model.ep_info_buffer else [np.nan]
        row = dict(steps=self.num_timesteps, minutes=round((time.time() - self.t0) / 60, 1),
                   mean_episode_reward=round(float(np.mean(ep_r)), 3), **{f"f1_{k}": v for k, v in f1.items()})
        path = self.out / "progress.csv"; new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader() if new else None; w.writerow(row)
        print(row, flush=True)
        if self.adaptive:
            cw = {c: 0.1 + (1 - f1.get(c, 0.0)) for c in self.cats}
            self.training_env.env_method("set_category_weights", cw)
        self.model.save(self.out / "ckpt.zip")
        self.n_eval = getattr(self, "n_eval", 0) + 1
        if isinstance(self.model, SAC) and self.n_eval % self.buffer_every == 0:
            self.model.save_replay_buffer(self.out / "buffer.pkl")
        (self.out / "state.json").write_text(json.dumps(dict(steps=self.num_timesteps)))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--cats", default="single")
    ap.add_argument("--steps", type=float, default=3e6); ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--eval-every", type=float, default=2e5); ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"]); ap.add_argument("--utd", type=float, default=0.25)
    ap.add_argument("--buffer-every", type=int, default=5)
    ap.add_argument("--reward", default="v1", choices=sorted(REWARDS))
    ap.add_argument("--gamma", type=float, default=0.8, help="SAC discount (OmniPiano protocol: 0.8)")
    ap.add_argument("--finger-ahead", action="store_true", help="also show which finger plays which key ahead")
    ap.add_argument("--torch-threads", type=int, default=0, help="threads for the network updates (main process)")
    ap.add_argument("--clips", default="", help="specialist mode: clips json (make_clips.py) ...")
    ap.add_argument("--clip", type=int, default=-1, help="... and the index of the one clip to train and score on")
    ap.add_argument("--stretch", type=float, default=1.0, help="train at a slower tempo (times x stretch); eval at full speed")
    ap.add_argument("--rand-start", type=float, default=0.0, help="train episodes start at a random offset in [0, x] s inside the clip")
    ap.add_argument("--piece", default="", help="specialist on a named piece, e.g. TwinkleTwinkleLittleStar:0:8")
    ap.add_argument("--fingering", default="annot", choices=["annot", "ot"])
    ap.add_argument("--no-place", action="store_true", help="hands start at the default pose")
    ap.add_argument("--lead", type=float, default=0.5)
    ap.add_argument("--overfit", type=int, default=0,
                    help="debug: train AND score on only the first N training segments (can it learn at all?)")
    a = ap.parse_args()
    global WEIGHTS; WEIGHTS = REWARDS[a.reward]
    if a.torch_threads:
        import torch; torch.set_num_threads(a.torch_threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cats = a.cats.split(",")
    segs = json.load(open(SEG))["train_segments"]
    tr, va = split(segs, cats)
    ENV_KW.update(fingering=a.fingering, place_hands=not a.no_place, lead=a.lead)
    if a.piece:
        name, t0, t1 = a.piece.split(":"); c = dict(file=name, t0=float(t0), t1=float(t1), category="piece")
        tr = va = [c]; cats = ["piece"]
    if a.clip >= 0:  # specialist: one clip, trained and scored on itself
        c = json.load(open(a.clips))["clips"][a.clip]; tr = va = [c]; cats = [c["category"]]
    if a.stretch != 1.0 or a.rand_start > 0:  # practice aids apply to training episodes only; eval stays full speed
        tr = [dict(c, stretch=a.stretch, rand_start=a.rand_start) for c in tr]
    if a.overfit:
        tr = tr[: a.overfit]; va = tr
    (out / "config.json").write_text(json.dumps(dict(vars(a), env_kw=ENV_KW, weights=WEIGHTS, n_train=len(tr), n_val=len(va)), indent=1))
    cw = {c: 1.0 for c in cats}
    venv = (SubprocVecEnv if a.envs > 1 else DummyVecEnv)([make(tr, i, cw, WEIGHTS, a.finger_ahead, ENV_KW) for i in range(a.envs)])
    ck = out / "ckpt.zip"
    Algo = SAC if a.algo == "sac" else PPO
    if ck.exists():
        model = Algo.load(ck, env=venv, device="cpu"); print("resumed at", model.num_timesteps, flush=True)
        if a.algo == "sac" and (out / "buffer.pkl").exists():
            model.load_replay_buffer(out / "buffer.pkl"); print("replay buffer", model.replay_buffer.size(), flush=True)
    elif a.algo == "sac":
        model = SAC("MlpPolicy", venv, gamma=a.gamma, batch_size=256, buffer_size=1_000_000, learning_starts=min(5000, int(a.steps) // 2),
                    tau=0.005, learning_rate=3e-4, train_freq=1, gradient_steps=max(1, round(a.utd * a.envs)),
                    policy_kwargs=dict(net_arch=[256, 256, 256]), seed=a.seed, device="auto", verbose=0)
    else:
        model = PPO("MlpPolicy", venv, n_steps=128, batch_size=4096, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=a.seed, device="cpu",
                    policy_kwargs=dict(net_arch=dict(pi=[512, 512, 256], vf=[512, 512, 256]), log_std_init=-1.0),
                    verbose=0)
    left = int(a.steps) - model.num_timesteps
    if left > 0:
        model.learn(left, callback=Progress(out, va, int(a.eval_every), a.adaptive, cats, a.buffer_every, a.finger_ahead), reset_num_timesteps=False)
    model.save(ck); venv.close()


if __name__ == "__main__":
    main()
