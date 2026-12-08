"""plan5 'fixed', arm kp x30: when do wrong key-frames happen? classify each by (arm command moving?, nearest finger
commanded pressing a note?, finger of a note being held past the arm's departure?). usage: $PY diag/fp_when.py --clip 470"""
import argparse, json, sys, collections as C
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "piano-runner/code/rm75-plan5"))
import diagnose as D, rm75_env as E, plan5 as F, plan as P
ap = argparse.ArgumentParser(); ap.add_argument("--clip", type=int); ap.add_argument("--kp", type=float, default=30); a = ap.parse_args()
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][a.clip]
g = E.make_seg_env([c], seed=0); pl = F.Planner5(g)
tgt, info = F.build(pl)
D.KP_SCALE = a.kp
L = D.run(g, pl, tgt, "real"); on, want, tips = L["on"], L["want"], L["tips"]; T = len(on)
ARM = {0: slice(0, 7), 1: slice(23, 30)}
mv = {s: np.r_[False, np.abs(np.diff(tgt[:, ARM[s]], axis=0)).max(1) > 1e-4] for s in (0, 1)}
cur = C.defaultdict(list)
for si, side in enumerate(("right", "left")):
    for n in info[side]:
        for t in range(n["t0"], min(n["t1"], T)): cur[t].append((si, n))
K = C.Counter(); z = []
for t in range(T):
    for k in np.where(on[t] & ~want[t])[0]:
        if want[max(0, t - 2):t, k].any(): K["late_release"] += 1; continue
        d = np.abs(tips[t, :, :, 1] - pl.key_y[k]) + 10 * np.maximum(0, tips[t, :, :, 2] - pl.key_top[k] - 0.01)
        s, f = np.unravel_index(np.argmin(d), d.shape)
        pressing = any(si == s and n["finger"] == f for si, n in cur[t])
        moving = bool(mv[s][min(t, len(tgt) - 1)])
        K[("press" if pressing else "nopress") + ("_moving" if moving else "_still")] += 1
        if not pressing and not moving: z.append(f)
print(json.dumps(dict(clip=a.clip, nps=c.get("notes_per_s"), fp=sum(K.values()), **K, idle_still_finger=dict(C.Counter(int(x) for x in z)))), flush=True)
