"""Plan-only geometry per note: lateral error of the planned finger at the planned arm pose, finger straight (hover)
and curled to the press command; also whether a plain IK (no pull to home) can reach the key at all."""
import json, sys, numpy as np
import rm75_env as E, plan as P
clips = json.load(open(sys.argv[1]))["clips"]; out = []
for ci in map(int, sys.argv[3:]):
    g = E.make_seg_env([clips[ci]], seed=0); pl = P.Planner(g)
    hw = pl.ph.bind(pl.task.piano._key_geoms).size[:, 1]
    tgt, info = P.build(pl)
    for side in ("right", "left"):
        ao, ho = P.SIDE[side]
        for n in info[side]:
            t = min(n["t0"] + 1, len(tgt) - 1); a = np.r_[tgt[t, ao:ao + 7], tgt[t, ho:ho + 16]].copy()
            a2 = a.copy(); a2[7 + P.KNUCKLE[n["finger"]]] = P.REST
            hov = pl.tips(side, a2)[n["finger"]][1] - pl.key_y[n["key"]]
            prs = pl.tips(side, a)[n["finger"]][1] - pl.key_y[n["key"]]
            out.append(dict(clip=ci, side=side, key=int(n["key"]), hover=float(hov), press=float(prs), hw=float(hw[n["key"]])))
json.dump(out, open(sys.argv[2], "w"))
