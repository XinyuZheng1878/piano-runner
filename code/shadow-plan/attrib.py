"""Frame-level loss attribution for a Shadow-hand controller (OmniPiano sim, seg_env clips), same idea as the RM75
plan5 diagnosis. F1 counts key-frames, so every missed frame (fn) and every wrong frame (fp) gets one cause.

Missed frame (key k wanted at step t, PIG finger f of that note):
  no_finger    the note has no usable finger (fingering outside 0-9)
  plan_off     the controller's own IK solution for f is not over key k (reach / conflicting notes / planned slide)
  track_off    IK solution over the key, the real fingertip is not (forearm rail / wrist / finger servo lag)
  not_down     fingertip over the key but not below the key top (finger descending too late / too high)
  down_silent  fingertip over the key and below its top, key not active (pressed too shallow / on the edge)
  onset_delay / release_early   the note did sound, this frame is before its first / after its last sounding frame
Wrong frame (key k active at t, not wanted):
  late_release  k was wanted within the previous 2 steps
  early_press   k is wanted within the next 3 steps
  moving_*      the hand's rail is moving (|v| > 0.05 m/s), else still_*; * = the body touching k (finger / other)
Per clip JSON to stdout. usage (from piano-runner/code):
  PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/attrib.py 470,108 [--ctl=phrase:PhrasePlanner] ['{cfg}']
"""
import json, sys, importlib, collections as C
import numpy as np
import seg_env as E

V_MOVE = 0.05
SITE = 0.008


def run(clip, ctl):
    env = E.make_seg_env([clip], seed=0, weights={"wrong_penalty": 0, "prepos": 0, "smooth": 0, "idle_lift": 0}, finger_ahead=True)
    env.reset(); ctl.reset(env); task = E.inner_task(env); ph = ctl.ph; m = ph.model.ptr; d = ph.data.ptr
    sites = [s for h in ctl.hands for s in h.sites]
    for h in ctl.hands:  # remember the targets each IK solve was given
        if not hasattr(h, "_solve0"):
            h._solve0 = h.solve
            def _s(targets, iters=None, h=h):
                h.last_tg = [None if g is None else (g[0], np.array(g[1], float).copy(), g[2]) for g in targets]
                return h._solve0(targets, iters)
            h.solve = _s
    L = C.defaultdict(list); touch_l = []
    done = False
    while not done:
        want = task._goal_state[0][:-1] > 0.5
        a = ctl.act(); _, _, te, tr, _ = env.step(a); done = te or tr
        on = np.asarray(task.piano.activation, bool)
        L["on"].append(on.copy()); L["want"].append(want.copy())
        L["tip"].append(np.array([ph.data.site_xpos[s].copy() for s in sites]))
        L["ik"].append(np.array([h.ik_xy[f] for h in ctl.hands for f in range(5)]))
        L["tg"].append([h.last_tg[f] for h in ctl.hands for f in range(5)])
        L["kq"].append(np.array(ph.bind(task.piano.joints).qpos) / np.array(ph.bind(task.piano.joints).range)[:, 1])
        L["v"].append([abs(float(ph.data.qvel[h.dadr[0]])) for h in ctl.hands])
        L["rail"].append([float(ph.data.qpos[h.qadr[0]]) for h in ctl.hands])
        L["rail_ik"].append([float(h.q[0]) if h.q is not None else np.nan for h in ctl.hands])
        L["plan"].append([float(ctl.plan[i][min(len(ctl.plan[i]) - 1, ctl.step_k)]) if hasattr(ctl, "plan") else np.nan for i in range(2)])
        tb = {}
        for ci in range(d.ncon):
            b1 = m.body(m.geom_bodyid[d.contact[ci].geom1]).name.split('/')[-1]; b2 = m.body(m.geom_bodyid[d.contact[ci].geom2]).name.split('/')[-1]
            for kb, hb in ((b1, b2), (b2, b1)):
                if 'key' in kb and 'key' not in hb:
                    try:
                        tb[int(kb.split('_')[-1])] = hb.replace("rh_", "R").replace("lh_", "L")
                    except ValueError:
                        pass
        touch_l.append(tb)
    on, want, tip, ik, v, rail, rail_ik = (np.array(L[k]) for k in ("on", "want", "tip", "ik", "v", "rail", "rail_ik"))
    tg = L["tg"]
    T = len(on)
    kg = ph.bind(task.piano._key_geoms); hw = kg.size[:, 1]; ky = kg.xpos[:, 1]; ktop = kg.xpos[:, 2] + kg.size[:, 2]
    N = task._notes; notes, open_ = [], {}
    for s in range(len(N) + 1):
        cur = {(int(n.key), int(n.fingering)) for n in N[s]} if s < len(N) else set()
        for kf in list(open_):
            if kf not in cur:
                notes.append(dict(key=kf[0], f=kf[1], t0=open_.pop(kf), t1=s))
        for kf in cur:
            if kf not in open_:
                open_[kf] = s
    off = int(np.argmax(want.any(1))) - min(n["t0"] for n in notes) if want.any() and notes else 0
    fn_c = C.Counter(); note_c = C.Counter(); owner = {}
    # the finger the controller actually uses (it may re-finger the score): its per-finger note lists, else PIG
    used = {}
    for g, lst in getattr(ctl, "segs", {}).items():
        for key, a, b in lst:
            used[(int(key), int(round(a / ctl.dt)))] = g
    for n in notes:
        n["f"] = used.get((n["key"], n["t0"]), n["f"] if not used else -1)
        t0, t1, k, f = n["t0"] + off, min(n["t1"] + off, T), n["key"], n["f"]
        if t0 >= T:
            continue
        snd = np.flatnonzero(on[t0:t1, k])
        note_c["hit" if len(snd) and snd[0] < 2 else ("late" if len(snd) else "missed")] += 1
        for t in range(t0, t1):
            owner[(t, k)] = f
            if on[t, k]:
                continue
            if not 0 <= f <= 9:
                c = "no_finger"
            elif len(snd):
                if t < t0 + snd[0]:
                    c = "onset_delay"
                else:
                    c = "release_early_" + ("offkey" if abs(tip[t, f, 1] - ky[k]) > hw[k] else ("up" if tip[t, f, 2] - 0.008 > ktop[k] else "down"))
            elif abs(ik[t, f, 1] - ky[k]) > hw[k]:
                g_ = tg[t][f]
                if g_ is None or g_[0] != "pt":
                    c = "plan_off_notarget"          # the finger is not aimed at any point (idle target)
                elif abs(g_[1][1] - ky[k]) > hw[k]:
                    c = "plan_off_otherkey"          # aimed at another key (overlapping notes of one finger)
                else:
                    # how far apart are the points this hand is asked to reach at once (pt targets, same hand)?
                    ys = [tg[t][g][1][1] for g in range(5 * (f // 5), 5 * (f // 5) + 5) if tg[t][g] is not None and tg[t][g][0] == "pt"]
                    span = (max(ys) - min(ys)) * 1000 if len(ys) > 1 else 0
                    c = "plan_off_ikfail_" + ("alone" if len(ys) == 1 else ("span<80" if span < 80 else ("span80-120" if span < 120 else "span>120")))
            elif abs(tip[t, f, 1] - ky[k]) > hw[k]:
                # rail error alone (the rail moves the hand sideways 1:1) enough to miss the key?
                c = "track_off_rail" if abs(rail[t, f // 5] - rail_ik[t, f // 5]) > 0.5 * hw[k] else "track_off_hand"
            elif tip[t, f, 2] - 0.008 > ktop[k]:   # site sits ~8 mm above the contact surface
                c = "not_down"
            else:
                c = "down_silent"
            fn_c[c] += 1
            if hasattr(ctl, "frame_log"):
                g_ = tg[t][f] if 0 <= f <= 9 else None
                ctl.frame_log.append(dict(t=t, k=int(k), f=int(f), c=c, kq=float(L["kq"][t][k]),
                                          dx=float(tip[t, f, 0] - g_[1][0]) if g_ is not None and g_[0] == "pt" else None,
                                          dz=float(tip[t, f, 2] - g_[1][2]) if g_ is not None and g_[0] == "pt" else None,
                                          dz_ik=float(ik[t, f, 2] - g_[1][2]) if g_ is not None and g_[0] == "pt" else None,
                                          ztop=float(tip[t, f, 2] - SITE - ktop[k]) if 0 <= f <= 9 else None,
                                          aud=getattr(ctl, "audit", {}).get((t, f))))
    fp_c = C.Counter()
    for t in range(T):
        for k in np.flatnonzero(on[t] & ~want[t]):
            if want[max(0, t - 2):t, k].any():
                c = "late_release"
            elif want[t + 1:t + 4, k].any():
                c = "early_press"
            else:
                side = 0 if (touch_l[t].get(k, "?")[:1] == "R") else 1
                body = touch_l[t].get(k, "none")
                kind = "pressing_finger" if any(owner.get((t, kk)) is not None and body[1:3] == ("th", "ff", "mf", "rf", "lf")[owner[(t, kk)] % 5]
                                               and body[:1] == "RL"[owner[(t, kk)] // 5] for kk in np.flatnonzero(want[t])) else "free_finger"
                if body in ("none", "?") or body[1:3] not in ("th", "ff", "mf", "rf", "lf"):
                    kind = "other_body"
                c = ("moving_" if v[t, side] > V_MOVE else "still_") + kind
            fp_c[c] += 1
    tp = int((on & want).sum()); fp = int((on & ~want).sum()); fn = int((~on & want).sum())
    return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), tp=tp, fp=fp, fn=fn, notes=dict(note_c), fn_causes=dict(fn_c),
                fp_causes=dict(fp_c), rail_moving_frac=round(float((v > V_MOVE).mean()), 3))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mod, cls = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--ctl=")), "phrase:PhrasePlanner").split(":")
    clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
    cfg = json.loads(args[1]) if len(args) > 1 else {}
    for c in args[0].split(","):
        ctl = getattr(importlib.import_module(mod), cls)(**cfg)
        r_ = run(clips[int(c)], ctl); print(json.dumps(dict(clip=int(c), nps=clips[int(c)]["notes_per_s"], loc=getattr(ctl, "loc_info", None), wh=getattr(ctl, "wh_info", None), **r_)), flush=True)
