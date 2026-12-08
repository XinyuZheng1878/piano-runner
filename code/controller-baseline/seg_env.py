"""Training env for the one-controller baseline: every episode is a new PIG segment.

Same robot, piano, action space and wrapper chain as the official OmniPiano TwoHand tasks, with:
  * the piece swapped each episode (task augmentation hook, no model rebuild);
  * the PIG human fingering as the command: obs gains the official `fingering` block (which finger of
    which hand must be on a key now), and the official annotation fingering reward is used; with
    finger_ahead=True also `fingering_ahead`: for now and every lookahead step, which finger plays which key;
  * each hand starts with the finger of its first note above that key (as in continuous playing),
    then LEAD seconds of silence before the first note;
  * extra reward terms (all can be weighted / switched off through `weights`):
      prepos   - fingers of notes starting within the lookahead already above their keys (sideways only)
      smooth   - penalty on the change of action between steps
      idle_lift- penalty on fingertips with nothing to play held higher than IDLE_MAX above the keys
      press    - official key reward; with wrong_penalty > 0 its free "no wrong key" half becomes a penalty
      sustain  - official pedal term, off by default (segments have no pedal)
      frame    - per step (correct - missed - wrong keys) / keys wanted: the frame-F1 counts directly
      onset    - per key that starts sounding: +onset if the score starts that key within ONSET_TOL and it was
                 not credited yet, otherwise -onset (rewards each correct new press, as in R7)
Policy inputs are only robot joint state, key state, the score goal and the finger command; rewards may
read anything in the simulator.

usage: env = make_seg_env(segments, seed=0, weights=dict(...), category_weights={...})
"""
import copy, dataclasses
import numpy as np
import omnipiano  # noqa: F401  (import first: fills the registry, avoids a circular import)
from dm_control.utils.rewards import tolerance
from dm_env_wrappers import (CanonicalSpecWrapper, ConcatObservationWrapper, EpisodeStatisticsWrapper,
                             ObservationActionRewardWrapper, SinglePrecisionWrapper)
from robopianist import music
from robopianist.music import midi_file
from omnipiano.configs import BenchmarkEnvConfig, RobustConfig, TaskVariantConfig
from omnipiano.envs.dm_env_adapter import DmEnvToGymnasium
from omnipiano.tasks.omni_piano_task import OmniPianoTask
from omnipiano.tasks.hand_spec import default_two_hand_specs
from mujoco_utils import composer_utils

LEAD = 0.5          # s of silence before the first note of a segment
IDLE_MAX = 0.03     # m above the key tops an idle fingertip may be before it is penalised
PREPOS_SPAN = 0.5   # s ahead in which upcoming notes count for pre-positioning
ONSET_TOL = 0.1     # s: a new press matches a score onset of the same key within this time
DEFAULT_WEIGHTS = dict(press=1.0, wrong_penalty=0.0, fingering=1.0, energy=1.0, forearm=1.0,
                       prepos=0.3, smooth=0.05, idle_lift=0.1,
                       sustain=0.0, onset=0.0, frame=0.0)  # PIG segments carry no pedal, so the pedal term would only pay for "pedal up"

_PIECES = {}


def _piece(fname, notes=None):
    """notes: optional (n, 4) [key 0-87, start s, end s, finger 0-9 (rh 0-4, lh 5-9) or -1] - a piece that is not a
    file (e.g. MIDI of a human recording); `fname` is then just its cache key."""
    if fname not in _PIECES and notes is not None:
        from note_seq.protobuf import music_pb2
        seq = music_pb2.NoteSequence()
        for k, t0, t1, f in np.asarray(notes, np.float64):
            n = seq.notes.add(); n.pitch = int(k) + 21; n.velocity = 80
            n.start_time = float(t0); n.end_time = float(t1); n.part = max(int(f), 0)
        seq.total_time = float(np.max(np.asarray(notes)[:, 2])) if len(notes) else 0.0
        _PIECES[fname] = midi_file.MidiFile(seq=seq)
    if fname not in _PIECES:
        # a PIG file name, or any piece name RoboPianist knows (e.g. "TwinkleTwinkleLittleStar")
        _PIECES[fname] = music.load(str(music._PIG_DIR / fname) if fname.endswith(".proto") else fname)
    return _PIECES[fname]


def cut(fname, t0, t1, stretch=1.0, notes=None):
    """Notes of `fname` starting in [t0, t1), shifted to start at 0 and cut at t1.
    stretch > 1 plays the passage slower (every time is multiplied by it): slow practice.
    notes: the piece's own notes when it is not a file (see _piece)."""
    src = _piece(fname, notes).seq
    seq = copy.deepcopy(src); del seq.notes[:]; del seq.control_changes[:]
    for n in src.notes:
        if t0 <= n.start_time < t1:
            m = seq.notes.add(); m.CopyFrom(n)
            m.start_time = (n.start_time - t0) * stretch; m.end_time = (min(n.end_time, t1) - t0) * stretch
    seq.total_time = (t1 - t0) * stretch
    return midi_file.MidiFile(seq=seq)


class SegmentSampler:
    """Picks a segment per episode; category weights can be changed between episodes."""

    def __init__(self, segments, category_weights=None, sequential=False):
        self.segments = segments; self.sequential = sequential; self._i = 0
        self.by_cat = {}
        for i, s in enumerate(segments):
            self.by_cat.setdefault(s["category"], []).append(i)
        self.set_weights(category_weights)
        self.current = None

    def set_weights(self, w):
        cats = sorted(self.by_cat)
        w = w or {c: 1.0 for c in cats}
        p = np.array([max(w.get(c, 0.0), 0.0) for c in cats]); p = p / p.sum()
        self.cats, self.p = cats, p

    def __call__(self, initial_value, random_state):
        if self.sequential:  # evaluation: walk the list in order
            s = self.segments[self._i % len(self.segments)]; self._i += 1
            self.current = s
            return cut(s["file"], s["t0"], s["t1"], notes=s.get("notes"))
        c = self.cats[random_state.choice(len(self.cats), p=self.p)]
        s = self.segments[self.by_cat[c][random_state.randint(len(self.by_cat[c]))]]
        self.current = s
        # practice aids (training only): start somewhere inside the passage; play it slower
        u = random_state.uniform(0.0, s["rand_start"]) if s.get("rand_start") else 0.0
        return cut(s["file"], s["t0"] + u, s["t1"], s.get("stretch", 1.0), s.get("notes"))


class SegmentTask(OmniPianoTask):
    def __init__(self, weights=None, finger_ahead=False, place_hands=True, **kw):
        self._place_hands = place_hands
        self.w = {**DEFAULT_WEIGHTS, **(weights or {})}
        self._finger_ahead = finger_ahead
        self._prev_action = None; self._smooth_pen = 0.0
        super().__init__(**kw)
        rf = self._reward_fn
        terms = dict(rf.reward_fns)
        for k in list(terms):
            rf.remove(k)
        # Re-add the official terms with weights, then ours.
        rf.add("key_press_reward", lambda ph: self.w["press"] * self._press(ph))
        if "fingering_reward" in terms:
            rf.add("fingering_reward", lambda ph: self.w["fingering"] * terms["fingering_reward"](ph))
        if "ot_fingering_reward" in terms:  # official OT term: any finger may take a key
            rf.add("ot_fingering_reward", lambda ph: self.w["fingering"] * terms["ot_fingering_reward"](ph))
        rf.add("energy_reward", lambda ph: self.w["energy"] * terms["energy_reward"](ph))
        if "forearm_reward" in terms:
            rf.add("forearm_reward", lambda ph: self.w["forearm"] * terms["forearm_reward"](ph))
        if "sustain_reward" in terms:
            rf.add("sustain_reward", lambda ph: self.w["sustain"] * terms["sustain_reward"](ph))
        rf.add("prepos_reward", lambda ph: self.w["prepos"] * self._prepos(ph))
        rf.add("smooth_reward", lambda ph: -self.w["smooth"] * self._smooth_pen)
        rf.add("idle_lift_reward", lambda ph: -self.w["idle_lift"] * self._idle_lift(ph))
        if self.w["onset"]:
            rf.add("onset_reward", lambda ph: self.w["onset"] * self._onset(ph))
        if self.w["frame"]:
            rf.add("frame_reward", lambda ph: self.w["frame"] * self._frame(ph))

    def _add_observables(self):
        super()._add_observables()
        if not self._finger_ahead:
            return
        from dm_control.composer.observation import observable

        def _ahead(physics):
            """Finger command for now and the lookahead steps: per step, per finger (rh 0-4, lh 0-4),
            [is used, key / 87] -> (n_steps_lookahead + 1) * 10 * 2 values."""
            del physics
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

    # --- episode start: put each hand's first-note finger above its key -------------------------
    def initialize_episode(self, physics, random_state):
        super().initialize_episode(physics, random_state)
        self._prev_action = None; self._smooth_pen = 0.0
        self._prev_on = np.zeros(self.piano.n_keys, bool); self._credited = set()
        self._onsets = {}  # key -> list of timesteps where the score starts it
        prev = set()
        for t, step in enumerate(self._notes):
            cur = {n.key for n in step}
            for k in cur - prev:
                self._onsets.setdefault(k, []).append(t)
            prev = cur
        first = {}
        for step in (self._notes if self._place_hands else []):
            for n in step:
                hand = 0 if n.fingering < 5 else 1
                first.setdefault(hand, n)
            if len(first) == 2:
                break
        # Move the hand with its forearm slide joint (not by moving the hand's base), so the joint reading
        # the policy sees tells where the hand is.
        for h, hand in enumerate(self.hands):
            if h not in first:
                continue
            n = first[h]
            j = physics.bind([jj for jj in hand.joints if jj.name.endswith("forearm_tx")][0])
            site = physics.bind(hand.fingertip_sites[n.fingering % 5])
            target = float(physics.bind(self.piano.keys[n.key].geom[0]).xpos[1]) + random_state.uniform(-0.01, 0.01)
            for _ in range(3):  # slide is linear along the keyboard; iterate to absorb any sign / scale
                y0 = float(site.xpos[1]); q0 = float(j.qpos[0])
                j.qpos[0] = q0 + 0.01; physics.forward(); dy = (float(site.xpos[1]) - y0) / 0.01
                j.qpos[0] = float(np.clip(q0 + (target - y0) / dy, j.range[0], j.range[1])); physics.forward()

    def before_step(self, physics, action, random_state):
        a = np.asarray(action, np.float64)
        self._smooth_pen = 0.0 if self._prev_action is None else float(np.mean((a - self._prev_action) ** 2))
        self._prev_action = a.copy()
        super().before_step(physics, action, random_state)

    # --- reward terms ---------------------------------------------------------------------------
    def _press(self, physics):
        on = np.flatnonzero(self._goal_current[:-1])
        rew = 0.0
        if on.size:
            actual = np.array(self.piano.state / self.piano._qpos_range[:, 1])
            rew += 0.5 * tolerance(self._goal_current[:-1][on] - actual[on], bounds=(0, 0.05),
                                   margin=0.5, sigmoid="gaussian").mean()
        off = np.flatnonzero(1 - self._goal_current[:-1])
        wrong = float(self.piano.activation[off].any())
        if self.w["wrong_penalty"] > 0:
            return rew - self.w["wrong_penalty"] * wrong
        return rew + 0.5 * (1 - wrong)

    def _frame(self, physics):
        """The frame-F1 counts of this step: (correct keys - missed keys - wrong keys) / keys wanted (min 1)."""
        want = np.asarray(self._goal_current[:-1]) > 0.5
        on = np.asarray(self.piano.activation, bool)
        return float((on & want).sum() - (~on & want).sum() - (on & ~want).sum()) / max(1, int(want.sum()))

    def _onset(self, physics):
        on = np.asarray(self.piano.activation, bool).copy()
        new = np.flatnonzero(on & ~self._prev_on); self._prev_on = on
        t = self._t_idx - 1  # the step just executed
        tol = int(round(ONSET_TOL / self.control_timestep))
        r = 0.0
        for k in new:
            c = [(abs(s - t), s) for s in self._onsets.get(int(k), []) if (int(k), s) not in self._credited
                 and abs(s - t) <= tol]
            if c:
                self._credited.add((int(k), min(c)[1])); r += 1.0
            else:
                r -= 1.0
        return r

    def _upcoming(self):
        t0 = self._t_idx; t1 = min(len(self._notes), t0 + int(round(PREPOS_SPAN / self.control_timestep)) + 1)
        return [n for t in range(t0, t1) for n in self._notes[t]]

    def _prepos(self, physics):
        ns = self._upcoming()
        if not ns:
            return 0.0
        d = []
        for n in ns:
            hand = self.hands[0 if n.fingering < 5 else 1]
            tip = physics.bind(hand.fingertip_sites[n.fingering % 5]).xpos
            key = physics.bind(self.piano.keys[n.key].geom[0]).xpos
            d.append(abs(float(key[1] - tip[1])))
        return float(np.mean(tolerance(np.array(d), bounds=(0, 0.01), margin=0.1, sigmoid="gaussian")))

    def _idle_lift(self, physics):
        busy = {(0 if n.fingering < 5 else 1, n.fingering % 5) for n in self._upcoming()}
        g = physics.bind(self.piano.keys[0].geom[0])
        top = float(g.xpos[2] + g.size[2])
        pen = []
        for h, hand in enumerate(self.hands):
            for f, site in enumerate(hand.fingertip_sites):
                if (h, f) in busy:
                    continue
                z = float(physics.bind(site).xpos[2])
                pen.append(max(0.0, z - top - IDLE_MAX) / IDLE_MAX)
        return float(np.mean(pen)) if pen else 0.0


def make_seg_env(segments, seed=0, weights=None, category_weights=None, sampler=None, sequential=False,
                 finger_ahead=False, fingering="annot", place_hands=True, lead=LEAD):
    """fingering: "annot" = PIG finger command in obs + annotation reward; "ot" = official OT reward, no
    finger command (as the official GeneralRL tasks). place_hands / lead: start pose and silence before notes."""
    cfg = dataclasses.replace(BenchmarkEnvConfig(), disable_fingering_reward=(fingering == "ot"))
    task_kw = {f: getattr(cfg, f) for f in ("n_steps_lookahead", "gravity_compensation", "reduced_action_space",
                                            "control_timestep", "wrong_press_termination",
                                            "disable_fingering_reward", "disable_forearm_reward",
                                            "disable_colorization", "disable_hand_collisions",
                                            "primitive_fingertip_collisions", "change_color_on_activation")}
    sampler = sampler or SegmentSampler(segments, category_weights, sequential)
    s0 = segments[0]

    def build(_seed):
        task = SegmentTask(weights=weights, finger_ahead=finger_ahead, place_hands=place_hands, task_config=TaskVariantConfig(), robust_config=RobustConfig(),
                           environment_noise_seed=None, midi=cut(s0["file"], s0["t0"], s0["t1"], notes=s0.get("notes")),
                           hand_specs=default_two_hand_specs(), trim_silence=False,
                           initial_buffer_time=lead, augmentations=[sampler], **task_kw)
        env = composer_utils.Environment(task=task, random_state=_seed, strip_singleton_obs_buffer_dim=True,
                                   legacy_step=True)
        task.disable_rendering_bookkeeping()
        env = EpisodeStatisticsWrapper(env, deque_size=1)
        env = ObservationActionRewardWrapper(env)
        env = ConcatObservationWrapper(env)
        env = CanonicalSpecWrapper(env, clip=True)
        return SinglePrecisionWrapper(env)

    gym_env = DmEnvToGymnasium(env_builder=build, seed=seed)
    gym_env.sampler = sampler
    gym_env.set_category_weights = sampler.set_weights
    return gym_env


def inner_task(env):
    e = env._env
    while hasattr(e, "_environment"):
        e = e._environment
    return e.task
