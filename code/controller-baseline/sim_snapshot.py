"""Save / restore the full state of a seg_env (physics + every Python-side counter), so a planner can try
action sequences from the current state and come back. Verified by check(): restore + same actions must give
identical observations and rewards."""
import copy, types
import mujoco, numpy as np

_SKIP_MODS = ("dm_control.mjcf",)
_OK_MODS = ("dm_control", "robopianist", "omnipiano", "seg_env", "mujoco_utils", "dm_env_wrappers", "gymnasium",
            "shimmy", "__main__")
_PLAIN = (int, float, bool, str, bytes, type(None), np.ndarray, np.generic, set, frozenset, list, tuple, dict)


def _plain(v, depth=0):
    if isinstance(v, (list, tuple, set, frozenset)):
        return depth < 3 and all(_plain(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return depth < 3 and all(_plain(k, depth + 1) and _plain(x, depth + 1) for k, x in v.items())
    if isinstance(v, np.ndarray):
        return v.dtype != object
    return isinstance(v, _PLAIN) or type(v).__name__ in ("NoteSequence",) or _is_note(v)


def _is_note(v):  # small dataclass-like records (e.g. notes) hold no simulator handles
    return hasattr(v, "__dataclass_fields__")


def _ours(o):
    m = type(o).__module__ or ""
    return m.startswith(_OK_MODS) and not m.startswith(_SKIP_MODS)


def _walk(root):
    seen, out, stack = set(), [], [root]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        d = getattr(o, "__dict__", None)
        if d is None:
            continue
        out.append(o)
        for v in list(d.values()):
            cands = v if isinstance(v, (list, tuple)) else (list(v.values()) if isinstance(v, dict) else [v])
            for c in cands:
                if hasattr(c, "__dict__") and _ours(c) and not isinstance(c, (types.FunctionType, types.MethodType)):
                    stack.append(c)
    return out


class Snapshotter:
    def __init__(self, gym_env):
        self.env = gym_env
        self.objs = _walk(gym_env)
        self.physics = None
        for o in self.objs:
            p = getattr(o, "_physics", None)
            if p is not None and hasattr(p, "data") and hasattr(p, "model"):
                self.physics = p
                break
        assert self.physics is not None, "physics not found"
        self.skipped = set()

    def save(self):
        p = self.physics
        d = mujoco.MjData(p.model.ptr)
        mujoco.mj_copyData(d, p.model.ptr, p.data.ptr)
        py = []
        for o in self.objs:
            st = {}
            for k, v in o.__dict__.items():
                if _plain(v):
                    try:
                        st[k] = copy.deepcopy(v)
                    except Exception:
                        self.skipped.add((type(o).__name__, k))
            py.append((o, st))
        return d, py

    def restore(self, snap):
        d, py = snap
        p = self.physics
        mujoco.mj_copyData(p.data.ptr, p.model.ptr, d)
        for o, st in py:  # overwrite only what changed, so shared objects keep their identity
            cur = o.__dict__
            for k, v in st.items():
                if k in cur and _same(cur[k], v):
                    continue
                cur[k] = copy.deepcopy(v)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    try:
        r = a == b
        return bool(r) if not isinstance(r, np.ndarray) else bool(r.all())
    except Exception:
        return False


def check(gym_env, n_pre=20, n=15, seed=0):
    rng = np.random.default_rng(seed)
    sh = gym_env.action_space.shape
    for _ in range(n_pre):
        gym_env.step(rng.uniform(-1, 1, sh))
    s = Snapshotter(gym_env); snap = s.save()
    acts = rng.uniform(-1, 1, (n,) + sh)
    a = [gym_env.step(x)[:2] for x in acts]
    s.restore(snap)
    b = [gym_env.step(x)[:2] for x in acts]
    return max(float(np.abs(x[0] - y[0]).max()) for x, y in zip(a, b)), max(abs(x[1] - y[1]) for x, y in zip(a, b))
