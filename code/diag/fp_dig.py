"""Dig into wrong keys / off-key plan poses for plan5 'fixed' with a stiff arm. usage: $PY diag/fp_dig.py --clip 470"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piano-runner/code/rm75-plan5"))
import diagnose as D, rm75_env as E, plan as P, plan5 as F
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--kp", type=float, default=30); a = ap.parse_args()
D.KP_SCALE = a.kp
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = F.Planner5(g)
kg = pl.ph.bind(pl.task.piano._key_geoms); pl.half_w = kg.size[:, 1].copy(); pl.key_front = kg.xpos[:, 0] + kg.size[:, 0]
tgt, info = F.build(pl)
notes = D.features(D.note_list(pl, info)); D.geom_check(pl, tgt, notes)
L = D.run(g, pl, tgt, "real")
on, want, tips = L["on"], L["want"], L["tips"]; T = len(on)
black = np.array([kg.size[k, 2] < kg.size[0, 2] * 0 + 1e9 for k in range(88)])  # placeholder
res = dict(clip=a.clip, nps=c.get("notes_per_s"))
# 1) off-key plan poses: does the planned fingertip reach the key later within the note (late arrival) or never (pose wrong)?
late = never = 0; never_dy = []
for n in notes:
    if abs(n["geom_dy"]) <= pl.half_w[n["key"]] or n["dropped"]:
        continue
    ok = False
    for t in range(n["t0"], min(n["t1"], len(tgt))):
        if abs(D.fk_tip(pl, n["side"], tgt[t], n["finger"])[1] - pl.key_y[n["key"]]) <= pl.half_w[n["key"]]:
            ok = True; break
    if ok: late += 1
    else: never += 1; never_dy.append(abs(n["geom_dy"]) * 1000)
res["geom_late"] = late; res["geom_never"] = never; res["geom_never_dy_mm"] = float(np.median(never_dy)) if never_dy else None
# 2) wrong key-frames: semitone distance to the nearest wanted key, and height of the nearest tip
cur = {}
for n in notes:
    for t in range(n["t0"], min(n["t1"], T)):
        cur.setdefault(t, []).append(n)
dist = []; kinds = dict(neighbour=0, idle=0, other=0, nowant=0)
idle_z = []
for t in range(T):
    for k in np.where(on[t] & ~want[t])[0]:
        if want[max(0, t - 2):t, k].any(): continue
        wk = np.where(want[t])[0]
        dist.append(int(np.abs(wk - k).min()) if len(wk) else 99)
        d = np.abs(tips[t, :, :, 1] - pl.key_y[k]) + 10 * np.maximum(0, tips[t, :, :, 2] - pl.key_top[k] - 0.01)
        s, f = np.unravel_index(np.argmin(d), d.shape)
        sides = {0 if n["side"] == "right" else 1 for n in cur.get(t, [])}
        if any((0 if n["side"] == "right" else 1, n["finger"]) == (s, f) for n in cur.get(t, [])): kinds["neighbour"] += 1
        elif s in sides: kinds["idle"] += 1; idle_z.append((tips[t, s, f, 2] - pl.key_top[k]) * 1000)
        elif not cur.get(t): kinds["nowant"] += 1
        else: kinds["other"] += 1
dist = np.array(dist)
res["fp_kinds"] = kinds
res["fp_semitone_dist"] = {str(x): int((dist == x).sum()) for x in (1, 2, 3)} | {">3": int(((dist > 3) & (dist < 99)).sum()), "none_wanted": int((dist == 99).sum())}
# idle fingers: how low do non-pressing fingers of an active hand hang relative to the key tops, at all times
low = []
for t in range(T):
    for n_side in (0, 1):
        act = {n["finger"] for n in cur.get(t, []) if (0 if n["side"] == "right" else 1) == n_side}
        if not act: continue
        for f in range(1, 5):
            if f in act: continue
            low.append(tips[t, n_side, f, 2] - pl.key_top.max())
low = np.array(low) * 1000
res["idle_tip_above_keytop_mm"] = dict(p10=float(np.percentile(low, 10)), med=float(np.median(low))) if len(low) else None
res["f1"] = D.analyse(pl, tgt, notes, L, "real")[1]["f1"]
print(json.dumps(res), flush=True)
