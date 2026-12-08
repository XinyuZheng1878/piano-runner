"""Where does the Shadow-hand rule planner (controller-baseline/ik_nominal.py) lose notes? Same clips as rm75.
Per note (PIG finger, key, onset, end): hit / ik_off (the IK's own solution puts the fingertip off the key at
onset+1: reach or conflicting fingers) / track_off (IK fine, actual fingertip off the key) / no_press (over the key,
key never sounded) / late (sounded >=2 steps late). Wrong key-frames: the touching body, and whether the wrong key is
a key of a note within +-4 steps (timing) or not (position).
usage: PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/diag_shadow.py 470 ['{cfg}'] [--ctl module:Class]"""
import json, sys, importlib, collections as C
import numpy as np
import seg_env as E

def run(clip, ctl, cfg_env=None):
    env = E.make_seg_env([clip], seed=0, weights={"wrong_penalty": 0, "prepos": 0, "smooth": 0, "idle_lift": 0}, finger_ahead=True)
    env.reset(); ctl.reset(env); task = E.inner_task(env); ph = ctl.ph; m = ph.model.ptr; d = ph.data.ptr
    sites = [s for h in ctl.hands for s in h.sites] if hasattr(ctl, "hands") else ctl.sites
    on_l, want_l, tip_l, iktip_l, touch = [], [], [], [], C.Counter()
    done = False
    while not done:
        want = task._goal_state[0][:-1] > 0.5
        a = ctl.act(); _, _, te, tr, _ = env.step(a); done = te or tr
        on = np.asarray(task.piano.activation, bool)
        on_l.append(on.copy()); want_l.append(want.copy()); tip_l.append(np.array([ph.data.site_xpos[s].copy() for s in sites]))
        ik = getattr(ctl, "ik_tips", None)
        iktip_l.append(ik() if ik else np.array([h.ik_xy[f] for h in ctl.hands for f in range(5)]))
        wrong = set(np.flatnonzero(on & ~want).tolist())
        for ci in range(d.ncon):
            b1 = m.body(m.geom_bodyid[d.contact[ci].geom1]).name.split('/')[-1]; b2 = m.body(m.geom_bodyid[d.contact[ci].geom2]).name.split('/')[-1]
            for kb, hb in ((b1, b2), (b2, b1)):
                if 'key' in kb and 'key' not in hb and int(kb.split('_')[-1]) in wrong:
                    touch[hb.replace("rh_", "").replace("lh_", "")] += 1
    on, want, tip, iktip = map(np.array, (on_l, want_l, tip_l, iktip_l))
    T = len(on)
    kg = ph.bind(task.piano._key_geoms); hw = kg.size[:, 1]; ky = kg.xpos[:, 1]
    # notes from the per-step score (steps are aligned with the logs: _notes[i] is the goal of step i)
    notes, open_ = [], {}
    N = task._notes
    for s in range(len(N) + 1):
        cur = {(int(n.key), int(n.fingering)) for n in N[s]} if s < len(N) else set()
        for kf in list(open_):
            if kf not in cur: notes.append(dict(key=kf[0], f=kf[1], t0=open_.pop(kf), t1=s))
        for kf in cur:
            if kf not in open_: open_[kf] = s
    # the goal used at log index i is _goal_state at step i -> _notes index offset
    off = int(np.argmax(want.any(1))) - min(n["t0"] for n in notes) if want.any() else 0
    cause = C.Counter(); per = []
    for n in notes:
        t0, t1, k, f = n["t0"] + off, n["t1"] + off, n["key"], n["f"]
        if t0 >= T or f < 0 or f > 9: cause["no_finger"] += 1; continue
        w = on[t0:min(t1, T), k]; ta = min(t0 + 1, T - 1)
        if w.any():
            c = "late" if int(np.argmax(w)) >= 2 else "hit"
        elif abs(iktip[ta, f, 1] - ky[k]) > hw[k] and not any(abs(iktip[t, f, 1] - ky[k]) <= hw[k] for t in range(t0, min(t1, T))):
            c = "ik_off"
        elif not any(abs(tip[t, f, 1] - ky[k]) <= hw[k] for t in range(t0, min(t1, T))):
            c = "track_off"
        else:
            c = "no_press"
        cause[c] += 1; per.append(dict(n, cause=c))
    fp = C.Counter()
    for t in range(T):
        for k in np.flatnonzero(on[t] & ~want[t]):
            if want[max(0, t - 2):t, k].any(): fp["late_release"] += 1; continue
            near = any(k == n["key"] and n["t0"] + off - 4 <= t < n["t1"] + off + 4 for n in notes)
            fp["timing" if near else "position"] += 1
    tp = int((on & want).sum()); fpn = int((on & ~want).sum()); fn = int((~on & want).sum())
    return dict(f1=round(2 * tp / max(2 * tp + fpn + fn, 1), 4), tp=tp, fp=fpn, fn=fn, notes=len(notes), note_causes=dict(cause),
                fp_causes=dict(fp), touch=dict(touch.most_common(8)))

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ctl_spec = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--ctl=")), "ik_nominal:IKNominal")
    mod, cls = ctl_spec.split(":")
    clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
    cfg = json.loads(args[1]) if len(args) > 1 else {}
    for c in args[0].split(","):
        ctl = getattr(importlib.import_module(mod), cls)(**cfg)
        print(json.dumps(dict(clip=int(c), nps=clips[int(c)]["notes_per_s"], **run(clips[int(c)], ctl))), flush=True)
