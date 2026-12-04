"""Same segment training as seg_env.py, but on the real robot model: two RM75 arms + two L20 hands
(ros2_ws third_party/robopianist, task PianoWithRM75L20). Same make_seg_env / inner_task interface, so
train_ppo.py uses it when ROBOT=rm75 is set.

Needs the ros2_ws robopianist first on PYTHONPATH (it shadows OmniPiano's copy); omnipiano is not imported.
PIG files: $PIG_DIR, else the first robopianist/music/data/pig_single_finger found on sys.path.

Differences from the Shadow-hand env (seg_env.py):
  * action is 47 joint/channel targets (arms 2x7, hands 2x16, sustain). The policy outputs a in [-1, 1];
    a = 0 is the static5 home pose, a = +-1 the joint/command limits (piecewise linear), so an untrained
    policy starts with the hands over the keys instead of at mid-range of every arm joint;
  * no forearm slide, so hands are not placed above the first note: the arms must move there;
  * arm and finger targets move at most ARM_STEP / HAND_STEP per step (real RM75 / L20 speeds); a simulator blow-up ends the episode;
  * home is static5 with both arms lowered by HOME_DROP and is reached during reset, before the score starts;
  * with RM75_PLAN set, the policy output is a residual added to a planned action sequence (rm75-plan/plan.py);
  * official RoboPianist reward terms of the task (plus the v3 frame term when weights['frame'] > 0) (key press, PIG fingering, energy, 0.5 for no collision /
    joint limit violation).
"""
import copy, glob, os, sys
from pathlib import Path
import numpy as np
import gymnasium as gym
from dm_control import composer
from dm_control.rl.control import PhysicsError
from dm_control.composer.observation import observable
from dm_env_wrappers import ConcatObservationWrapper
from robopianist.music import midi_file
from robopianist.suite.tasks.piano_with_rm75_l20 import PianoWithRM75L20, RM75MidiFile

LEAD = 0.5
RES_ARM = float(os.environ.get("RM75_RES_ARM", "0.05"))   # residual range, in normalised action units
RES_HAND = float(os.environ.get("RM75_RES_HAND", "0.5"))
SETTLE = int(os.environ.get("RM75_SETTLE", "10"))  # control steps spent moving to home at reset (added to the lead)
# robustness training (training envs only, not evaluation / export): every episode a random constant arm joint
# offset (calibration error, rad, std) plus per-step arm noise is added to what the simulated robot receives
DR_ARM = float(os.environ.get("RM75_DR_ARM", "0")); DR_NOISE = float(os.environ.get("RM75_DR_NOISE", "0"))
FREEZE_UNUSED = os.environ.get("RM75_FREEZE_UNUSED", "") == "1"
# measured real piano vs the sim (calib_piano.py solve): "dx,dy,dz,yaw_deg,cx,cy,cz" in the right arm base frame (m),
# the turn is about the vertical axis through (cx,cy,cz); the piano is moved so the sim matches the real setup
PIANO_SHIFT = os.environ.get("RM75_PIANO_SHIFT", "")  # no residual on a side the plan never moves
HOME_DROP = float(os.environ.get("RM75_HOME_DROP", "0.08"))  # rad off arm joint 2 at home: static5 leaves fingertips
# ~4.5 cm above the keys and a finger alone can reach down only ~2.6 cm; 0.08 puts them ~0.5 cm above the key tops


def _pig_dir():
    if os.environ.get("PIG_DIR"):
        return Path(os.environ["PIG_DIR"])
    for p in sys.path:
        for d in glob.glob(os.path.join(p, "**", "robopianist", "music", "data", "pig_single_finger"), recursive=True):
            if glob.glob(os.path.join(d, "*.proto")):
                return Path(d)
    raise FileNotFoundError("PIG data not found: set PIG_DIR")


_PIECES = {}


def _piece(fname):
    if fname not in _PIECES:
        f = _pig_dir() / fname
        if not f.exists() and os.environ.get("RM75_SONGS"):  # extra pieces (rm75-plan/songs) in the same format
            f = Path(os.environ["RM75_SONGS"]) / fname
        _PIECES[fname] = midi_file.MidiFile.from_file(str(f))  # PIG: finger in note.part
    return _PIECES[fname]


def cut(fname, t0, t1, stretch=1.0):
    src = _piece(fname).seq
    seq = copy.deepcopy(src); del seq.notes[:]; del seq.control_changes[:]
    for n in src.notes:
        if t0 <= n.start_time < t1:
            m = seq.notes.add(); m.CopyFrom(n)
            m.start_time = (n.start_time - t0) * stretch; m.end_time = (min(n.end_time, t1) - t0) * stretch
    seq.total_time = (t1 - t0) * stretch
    return RM75MidiFile(seq=seq, annotated=True)  # all-thumb (part 0) clips still count as fingered


class SegmentSampler:
    def __init__(self, segments, sequential=False):
        self.segments, self.sequential, self._i, self.current = segments, sequential, 0, None

    def set_weights(self, w):  # single-clip specialists: nothing to weight
        pass

    def __call__(self, initial_value, random_state):
        if self.sequential:
            s = self.segments[self._i % len(self.segments)]; self._i += 1
            self.current = s
            return cut(s["file"], s["t0"], s["t1"])
        s = self.segments[random_state.randint(len(self.segments))]; self.current = s
        u = random_state.uniform(0.0, s["rand_start"]) if s.get("rand_start") else 0.0
        return cut(s["file"], s["t0"] + u, s["t1"], s.get("stretch", 1.0))


class SegmentTask(PianoWithRM75L20):
    def __init__(self, finger_ahead=False, **kw):
        self._finger_ahead = finger_ahead
        super().__init__(**kw)

    def _add_observables(self):
        super()._add_observables()
        if not self._finger_ahead:
            return

        def _ahead(physics):
            n = self._n_steps_lookahead + 1
            out = np.zeros((n, 10, 2))
            for i in range(n):
                t = self._t_idx + i
                if t >= len(self._notes):
                    break
                for note in self._notes[t]:
                    if 0 <= note.fingering < 10:
                        out[i, note.fingering] = (1.0, note.key / 87.0)
            return out.ravel()

        ob = observable.Generic(_ahead); ob.enabled = True
        self._task_observables["fingering_ahead"] = ob


class GymEnv(gym.Env):
    """dm_env -> gymnasium, with the home-centred action map. Episodes end when the score ends."""

    def __init__(self, env, task):
        self._env, self.task = env, task
        spec = env.action_spec()
        self.lo, self.hi = spec.minimum.astype(np.float64), spec.maximum.astype(np.float64)
        home = task.home_action.astype(np.float64).copy()
        home[[1, 24]] -= HOME_DROP  # lower both arms (joint 2) so single fingers can press keys
        self.home = np.clip(home, self.lo, self.hi)
        self.frame_w = 0.0
        ts = env.reset()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, ts.observation.shape, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(self.lo),), np.float32)

    def to_targets(self, a):
        a = np.clip(np.asarray(a, np.float64), -1, 1)
        t = np.where(a >= 0, self.home + a * (self.hi - self.home), self.home + a * (self.home - self.lo))
        t[-1] = 0.5 * (a[-1] + 1) * (self.hi[-1] - self.lo[-1]) + self.lo[-1]  # sustain: plain map
        return np.clip(t, self.lo, self.hi)

    ARM = np.r_[0:7, 23:30]   # arm joint targets in the 47-vector
    ARM_STEP = 0.15           # rad per 50 ms control step (3 rad/s = 172 deg/s; RM75 spec 180-225 deg/s)
    HAND = np.r_[7:23, 30:46] # L20 command channels (0-255 over each joint's range)
    HAND_STEP = 30.0          # units per step: ~10 deg / 50 ms = ~200 deg/s (L20 spec 115-250 deg/s, 0.9 s open-close);
                              # without it the simulated fingers move ~5000 deg/s

    def reset(self, seed=None, options=None):
        ts = self._env.reset(); self.prev = self.home.copy()
        self.dr_off = self.np_random.normal(0, self.dr_arm, len(self.ARM)) if self.dr_arm else 0.0
        for _ in range(SETTLE):  # move to the lowered home; make_seg_env adds this time to the lead
            ts = self._env.step(self.home)
        self._obs = ts.observation.astype(np.float32)
        return self._obs, {}

    dr_arm = dr_noise = 0.0
    plan = None  # residual mode: (T, 47) planned actions indexed like task._notes; the policy adds a small correction

    def step(self, a):
        if self.plan is not None:
            base = self.plan[min(self.task._t_idx, len(self.plan) - 1)]
            a = np.clip(base + self.res_scale * np.clip(a, -1, 1), -1, 1)
        t = self.to_targets(a)
        t[self.ARM] = self.prev[self.ARM] + np.clip(t[self.ARM] - self.prev[self.ARM], -self.ARM_STEP, self.ARM_STEP)
        t[self.HAND] = self.prev[self.HAND] + np.clip(t[self.HAND] - self.prev[self.HAND], -self.HAND_STEP, self.HAND_STEP)
        self.prev = t
        if self.dr_arm or self.dr_noise:
            t = t.copy(); t[self.ARM] += self.dr_off + (self.np_random.normal(0, self.dr_noise, len(self.ARM)) if self.dr_noise else 0.0)
            t = np.clip(t, self.lo, self.hi)
        try:
            ts = self._env.step(t)
        except PhysicsError:  # simulator blew up (rare, early random policies): end the episode, no reward
            self.physics_errors = getattr(self, "physics_errors", 0) + 1
            return self._obs, 0.0, True, False, {"physics_error": True}
        self._obs = ts.observation.astype(np.float32)
        r = float(ts.reward or 0.0)
        if self.frame_w:  # same frame term as seg_env v3: (tp - fn - fp) / wanted
            want = np.asarray(self.task._goal_current[:-1]) > 0.5; on = np.asarray(self.task.piano.activation, bool)
            r += self.frame_w * float((on & want).sum() - (~on & want).sum() - (on & ~want).sum()) / max(1, int(want.sum()))
        # as OmniPiano's adapter: discount 0 = the task ended it, otherwise the score ran out (time limit)
        term = bool(ts.last() and ts.discount == 0.0)
        return self._obs, r, term, bool(ts.last() and not term), {}


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def shift_piano(task, spec):
    """Move the piano's attachment frame by a calib_piano.py result (see PIANO_SHIFT)."""
    from dm_control import mjcf
    v = [float(x) for x in spec.split(",")]
    d, yaw, c = np.array(v[0:3]), np.radians(v[3]), np.array(v[4:7])
    hb = task.right_hand.root_body
    pb = np.array(hb.pos if hb.pos is not None else [0, 0, 0], float)
    Rb = _quat_mat(hb.quat if hb.quat is not None else [1, 0, 0, 0])
    frame = mjcf.get_attachment_frame(task.piano.mjcf_model)
    p0 = np.array(frame.pos if frame.pos is not None else [0, 0, 0], float)
    q0 = np.array(frame.quat if frame.quat is not None else [1, 0, 0, 0], float)
    cw, dw = pb + Rb @ c, Rb @ d
    cz, sz = np.cos(yaw), np.sin(yaw); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    frame.pos = cw + Rz @ (p0 - cw) + dw
    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]); w1, x1, y1, z1 = qz; w2, x2, y2, z2 = q0
    frame.quat = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def make_seg_env(segments, seed=0, weights=None, category_weights=None, sampler=None, sequential=False,
                 finger_ahead=False, fingering="annot", place_hands=True, lead=LEAD):
    """category_weights / place_hands are accepted for interface parity and ignored; of weights only 'frame' is used."""
    sampler = sampler or SegmentSampler(segments, sequential)
    s0 = segments[0]
    task = SegmentTask(finger_ahead=finger_ahead, midi=cut(s0["file"], s0["t0"], s0["t1"]),
                       trim_silence=False, initial_buffer_time=lead + SETTLE * 0.05, augmentations=[sampler],
                       disable_fingering_reward=(fingering == "ot"),
                       change_color_on_activation=False, gravity_compensation=True)
    if PIANO_SHIFT:
        shift_piano(task, PIANO_SHIFT)
    env = composer.Environment(task=task, random_state=seed, strip_singleton_obs_buffer_dim=True)
    env = ConcatObservationWrapper(env)  # float32 cast in GymEnv (SinglePrecisionWrapper breaks on numpy 2)
    g = GymEnv(env, task)
    g.frame_w = float((weights or {}).get("frame", 0.0))
    if os.environ.get("RM75_PLAN"):  # residual RL on top of a score-driven plan (rm75-plan/plan.py --out)
        g.plan = np.load(os.environ["RM75_PLAN"])["actions"]
        g.res_scale = np.r_[np.full(7, RES_ARM), np.full(16, RES_HAND), np.full(7, RES_ARM), np.full(16, RES_HAND), 0.0]
        if FREEZE_UNUSED:
            for sl in (slice(0, 23), slice(23, 46)):
                if np.ptp(g.plan[:, sl], 0).max() < 1e-9:
                    g.res_scale[sl] = 0.0
    if not sequential:  # training envs only
        g.dr_arm, g.dr_noise = DR_ARM, DR_NOISE
    g.sampler = sampler; g.set_category_weights = sampler.set_weights
    return g


def inner_task(env):
    return env.task
