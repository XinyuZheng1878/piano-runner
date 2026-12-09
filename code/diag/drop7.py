"""why do held keys stop sounding before t1? (plan7-best, ideal arm). usage: $PY drop7.py <clip>"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "piano-runner/code/rm75-plan7"); sys.path.insert(0, "diag")
import plan7 as S, diagnose as D, rm75_env as E
S.THUMB, S.ASSIGN, S.MOVE, S.PRESS_LAG, S.WAIT_ARRIVE = 1, "phrase", "liftfit", 0, 1
c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][int(sys.argv[1])]
g = E.make_seg_env([c], seed=0); pl = S.Planner7(g); tgt, info = S.build(pl)
D.KP_SCALE = 1; L = D.run(g, pl, tgt, "ideal"); on, depth, tips, cmd = L["on"], L["depth"], L["tips"], L["cmd"]
from collections import Counter
C = Counter()
for s in ("right", "left"):
    ao, ho = S.Q.SIDE[s]; si = 0 if s == "right" else 1
    mv = np.r_[False, np.abs(np.diff(tgt[:, ao:ao + 7], axis=0)).max(1) > 1e-4]
    for n in info[s]:
        k, t0, t1 = n["key"], n["t0"], n["t1"]
        if t1 - t0 < 4: continue
        for t in range(t0 + 2, t1 - 1):
            if on[t, k]: continue
            f = n["finger"]; ch = [ho + x for x in S.CH5[f]]
            cmd_pressing = np.allclose(tgt[t, ch], tgt[t0 + 1, ch], atol=1)
            why = ("arm_moving" if mv[t] else "arm_still") + ("_cmd_pressing" if cmd_pressing else "_cmd_changed") + \
                  f"_depth{min(int(depth[t][k]*10),9)}" + ("_tipoff" if abs(tips[t][si, f, 1] - pl.key_y[k]) > 0.007 else "")
            C[why] += 1
print(sys.argv[1], C.most_common(12))
