"""debug notes whose IK fingertip never gets over the key (phrase planner)"""
import json, sys, numpy as np, seg_env as E, collections as C
from phrase import PhrasePlanner
clips = json.load(open("controller-baseline/out/clips.json"))["clips"]
for cid in map(int, sys.argv[1].split(",")):
    env = E.make_seg_env([clips[cid]], seed=0, weights={"wrong_penalty": 0, "prepos": 0, "smooth": 0, "idle_lift": 0}, finger_ahead=True)
    env.reset(); ctl = PhrasePlanner(); ctl.reset(env); task = E.inner_task(env); ph = ctl.ph
    kg = ph.bind(task.piano._key_geoms); hw = kg.size[:, 1]; ky = kg.xpos[:, 1]
    logs = []; done = False
    while not done:
        a = ctl.act(); _, _, te, tr, _ = env.step(a); done = te or tr
        logs.append(dict(ik=np.array([h.ik_xy[f] for h in ctl.hands for f in range(5)]), sl=[ph.data.qpos[h.qadr[0]] for h in ctl.hands],
                         slq=[h.q[0] for h in ctl.hands]))
    T = len(logs); dt = ctl.dt; bad = C.Counter(); ex = []
    for g in range(10):
        side, f = divmod(g, 5)
        h = ctl.hands[side]
        for key, ton, toff in ctl.segs[g]:
            t0, t1 = int(round(ton / dt)), int(round(toff / dt))
            if t0 >= T: continue
            errs = [logs[t]["ik"][g][1] - ky[key] for t in range(t0, min(t1, T))]
            if min(abs(e) for e in errs) <= hw[key]: continue
            t = min(t0, T - 1)
            pl = ctl.plan[side][t]; sl = logs[t]["slq"][side]
            # interval of this note
            tx0 = None
            bad[("thumb" if f == 0 else "finger") + ("_black" if kg.size[key, 2] < kg.size[0, 2] or ky[key] == 0 else "")] += 1
            ex.append((side, f, key, t0, round(errs[0] * 1000, 1), round((pl - sl) * 1000, 1), ctl.info))
    print(cid, dict(bad)); [print("  side,f,key,t0, ik_dy mm, plan-slideIK mm:", e[:6]) for e in ex[:12]]
