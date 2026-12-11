"""Piano environment for forward-backward (FB-CPR) training.

Each env plays random 8 s clips from a pool. Per step it hands back:
  obs   - what the FB actor / F / discriminator see (no score!): joint pos (52), joint change since last step (52),
          key state (88), sustain (1), fingertip xyz (30), previous action (45)                      -> OBS_DIM
  ach   - goal features of the state reached: which keys are sounding (88, binary). B only ever sees these.
  score - the score's key targets for the next steps: frame k = keys that must sound after k+1 steps (11 x 88)
  full  - the original 1396-d observation (only needed to drive the SAC specialists when recording experts)
The score is only used to build the intent z (tracking), never fed to the networks directly.

Workers run in subprocesses (one env each); VecPianoEnv steps them in lock-step and auto-resets.
"""
import multiprocessing as mp
import numpy as np

N_KEYS = 88
LOOK = 11                  # goal frames in the official obs (now + 10 lookahead)
# slices of the concatenated official obs (keys sorted alphabetically by dm_env_wrappers)
S_ACT, S_GOAL, S_LH, S_KEYS, S_SUS, S_RH = (slice(0, 45), slice(275, 1254), slice(1254, 1280), slice(1280, 1368),
                                            slice(1368, 1369), slice(1370, 1396))
OBS_DIM = 52 + 52 + 88 + 1 + 30 + 45
# key on/off as MIDI gives it, from the normalised key depth: the piano's own activation rule
# (|angle - max| <= 0.5 deg), max 0.06657 rad for white keys, 0.08866 rad for black keys
_BLACK = np.array([[0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1][k % 12] for k in range(N_KEYS)], bool)
KEY_ON_THR = np.where(_BLACK, 1 - 0.00872665 / 0.08865588, 1 - 0.00872665 / 0.06656816).astype(np.float32)
S_OBS_KEYS = slice(104, 192)


def keys_onoff(obs):
    """(..., OBS_DIM) obs -> copy with the key-depth block replaced by on/off (1.0 / 0.0)"""
    o = np.array(obs, np.float32, copy=True)
    o[..., S_OBS_KEYS] = (o[..., S_OBS_KEYS] >= KEY_ON_THR - 1e-6).astype(np.float32)
    return o


WEIGHTS = {"wrong_penalty": 0.0, "prepos": 0.0, "smooth": 0.0, "idle_lift": 0.0}


def score_frames(full):
    """(…, 1396) official obs -> (…, LOOK, 88) key targets."""
    g = full[..., S_GOAL].reshape(*full.shape[:-1], LOOK, N_KEYS + 1)
    return (g[..., :N_KEYS] > 0.5).astype(np.float32)


class FBView:
    """Turns one seg_env's official observation into the FB views. Needs the task for fingertips / activation."""

    def __init__(self, env):
        import seg_env as E
        self.env = env; self.E = E

    def reset_view(self):
        self.task = self.E.inner_task(self.env)
        e = self.env._env
        while not hasattr(e, "physics"):
            e = getattr(e, "_environment", None) or getattr(e, "_env")
        self.physics = e.physics
        self.sites = [s for h in self.task.hands for s in h.fingertip_sites]
        self.prev_q = None

    def __call__(self, full):
        q = np.concatenate([full[S_LH], full[S_RH]])
        dq = np.zeros_like(q) if self.prev_q is None else q - self.prev_q
        self.prev_q = q
        tips = np.concatenate([self.physics.bind(s).xpos for s in self.sites]).astype(np.float32)
        obs = np.concatenate([q, dq * 10.0, full[S_KEYS], full[S_SUS], tips, full[S_ACT]]).astype(np.float32)
        ach = np.asarray(self.task.piano.activation, np.float32).copy()
        return obs, ach, score_frames(full)


class Degrade:
    """Real-robot input conditions for one env (training-time randomisation).
    keys_onoff: key block = on/off. obs_delay_max: per episode the policy's obs is d ~ U{0..max} control steps old
    (ach, score and stats stay current: only what the policy sees is late). act_delay_max: per episode the env
    applies the action sent d ~ U{0..max} steps earlier (the first action is held until then)."""

    def __init__(self, seed, keys_onoff=False, obs_delay_max=0, act_delay_max=0):
        self.k, self.om, self.am = keys_onoff, obs_delay_max, act_delay_max
        self.rng = np.random.default_rng(seed + 7919); self.new_episode()

    def new_episode(self):
        self.od = int(self.rng.integers(0, self.om + 1)) if self.om else 0
        self.ad = int(self.rng.integers(0, self.am + 1)) if self.am else 0
        self.obuf, self.abuf = [], []

    def obs(self, o):
        if self.k:
            o = keys_onoff(o)
        self.obuf.append(o); self.obuf = self.obuf[-(self.om + 1):]
        return self.obuf[max(0, len(self.obuf) - 1 - self.od)]

    def act(self, a):
        self.abuf.append(np.asarray(a, np.float32)); self.abuf = self.abuf[-(self.am + 1):]
        return self.abuf[max(0, len(self.abuf) - 1 - self.ad)]


def _worker(conn, clips, seed, opts=None):
    import seg_env as E
    env = E.make_seg_env(clips, seed=seed, weights=WEIGHTS, finger_ahead=True)
    view = FBView(env); deg = Degrade(seed, **(opts or {}))

    def reset():
        full, _ = env.reset(); view.reset_view(); deg.new_episode()
        o, a, s = view(full)
        return deg.obs(o), a, s, full

    cur = reset()
    while True:
        cmd, arg = conn.recv()
        if cmd == "step":
            # want = score target for this step, judged on the keys after the step (frame F1)
            want = cur[2][0] > 0.5
            full, r, te, tr, _ = env.step(deg.act(arg))
            o, a, s = view(full); o = deg.obs(o)
            on = a > 0.5
            stats = (int((on & want).sum()), int((on & ~want).sum()), int((~on & want).sum()))
            done = te or tr
            out = dict(obs=o, ach=a, score=s, full=full, terminated=bool(te), done=bool(done), stats=stats)
            if done:
                cur = reset()
                out.update(reset_obs=cur[0], reset_ach=cur[1], reset_score=cur[2], reset_full=cur[3])
            else:
                cur = (o, a, s, full)
            conn.send(out)
        elif cmd == "reset":
            cur = reset(); conn.send(dict(obs=cur[0], ach=cur[1], score=cur[2], full=cur[3]))
        elif cmd == "set_eval":  # play these clips in order, from the first, at each following reset
            env.sampler.segments = list(arg); env.sampler.sequential = True; env.sampler._i = 0
            conn.send(True)
        elif cmd == "set_clips":
            env.sampler.segments = arg if hasattr(env.sampler, "segments") else None
            conn.send(True)
        elif cmd == "close":
            conn.close(); return


class VecPianoEnv:
    """n envs in subprocesses; clips_per_env: list (one per env) of clip lists to sample from."""

    def __init__(self, clips_per_env, seed=0, opts=None):
        """opts: Degrade options (keys_onoff, obs_delay_max, act_delay_max) for every env; None = sim as is"""
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i, cl in enumerate(clips_per_env):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, cl, seed + i, opts), daemon=True); p.start()
            self.conns.append(a); self.procs.append(p)
        self.n = len(self.conns)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        outs = [c.recv() for c in self.conns]
        return {k: np.stack([o[k] for o in outs]) for k in ("obs", "ach", "score", "full")}

    def set_eval(self, lists):
        """lists: one clip list per env; from the next reset each env plays its list in order."""
        for c, l in zip(self.conns, lists):
            c.send(("set_eval", l))
        return [c.recv() for c in self.conns]

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        return [c.recv() for c in self.conns]

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
