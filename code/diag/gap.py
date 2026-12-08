"""Error budget of the pure plan (rm75-plan/plan.py), per planned note, along the chain
   plan (ideal targets) -> command (after the per-step speed limits) -> joints actually reached -> fingertip.

For the pressing finger at onset+1 and over the note, lateral (y) / front-back (x) / height (z) error of its tip vs
the key, computed with forward kinematics of
   P: planned targets,  C: commanded targets,  A: actual arm joints + commanded finger joints,  R: all actual joints.
P->C = speed limits, C->A = arm tracking, A->R = finger tracking (incl. key reaction / contact).
Also the finger joint deflection while pressing vs free, and whether R's tip goes deep enough.

usage: source diag/env.sh; "$PY" diag/gap.py --clip 470 [--planner plan|plan3 --targets npz] --out diag/out_gap
"""
import argparse, json
from pathlib import Path
import numpy as np
import rm75_env as E
import plan as P

SIDES = ("right", "left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=int, default=470)
    ap.add_argument("--clips", default=str(Path(E.__file__).parent / "out" / "clips.json"))
    ap.add_argument("--planner", default="plan"); ap.add_argument("--targets")
    ap.add_argument("--out", default="diag/out_gap")
    a = ap.parse_args()
    c = json.load(open(a.clips))["clips"][a.clip]
    g = E.make_seg_env([c], seed=0)
    if a.planner == "plan2":
        import plan2 as Q
        pl = Q.Planner2(g); tgt, info = Q.build(pl)
    else:
        pl = P.Planner(g); tgt, info = P.build(pl)
    if a.planner == "plan3":
        tgt = np.load(a.targets)["targets"]
    task = g.task
    hands = {s: pl.hands[s] for s in SIDES}
    g.reset()
    off = task._t_idx
    L = dict(cmd=[], q=[], tips=[], on=[], depth=[])
    while True:
        t = min(task._t_idx, len(tgt) - 1)
        _, _, te, tr, inf = g.step(P.to_action(g, tgt[t]))
        ph = g._env.physics
        L["cmd"].append(g.prev.copy())
        L["q"].append({s: ph.bind(hands[s].joints).qpos.copy() for s in SIDES})
        L["tips"].append(np.array([[ph.named.data.site_xpos[f"{s}_rm75_l20/{s}_{f}_tip"] for f in P.FINGERS] for s in SIDES]))
        L["on"].append(np.asarray(task.piano.activation, bool).copy())
        L["depth"].append(np.asarray(task.piano._normalized_state).copy())
        if te or tr or inf.get("physics_error"):
            break
    T = len(L["cmd"])
    idx = lambda t: t - off  # log index of note time t
    kg = pl.ph.bind(task.piano._key_geoms)
    half_w = kg.size[:, 1]; front = kg.xpos[:, 0] + kg.size[:, 0]

    def fk_q(side, q):
        pl.ph.bind(hands[side].joints).qpos = q; pl.ph.forward()
        return np.array([pl.ph.named.data.site_xpos[f"{side}_rm75_l20/{side}_{f}_tip"] for f in P.FINGERS])

    def a23(side, v47):
        ao, ho = P.SIDE[side]; return np.r_[v47[ao:ao + 7], v47[ho:ho + 16]]

    rows = []
    for side in SIDES:
        si = SIDES.index(side)
        for n in info[side]:
            f, k, t0, t1 = n["finger"], n["key"], n["t0"], max(n["t1"], n["t0"] + 1)
            i0 = idx(t0 + 1)
            if i0 < 0 or i0 >= T:
                continue
            qc = hands[side].targets(a23(side, L["cmd"][i0]))
            qa = L["q"][i0][side]
            tipP = pl.tips(side, a23(side, tgt[min(t0 + 1, len(tgt) - 1)]))[f]
            tipC = fk_q(side, qc)[f]
            tipA = fk_q(side, np.r_[qa[:7], qc[7:]])[f]
            tipR = L["tips"][i0][si, f]
            hit = bool(np.array(L["on"][max(0, idx(t0)):max(0, idx(t1))])[:, k].any()) if idx(t1) > 0 else False
            rel = lambda p: [float(p[1] - pl.key_y[k]), float(p[0] - front[k]), float(p[2] - pl.key_top[k])]
            # finger joint deflection (actual - commanded) for this finger's joints, pressing vs not
            dq_f = float(np.abs(qa[7:] - qc[7:]).max())
            rows.append(dict(side=side, finger=f, key=k, t0=t0, hit=hit, half_w=float(half_w[k]), black=bool(pl.black[k]),
                             P=rel(tipP), C=rel(tipC), A=rel(tipA), R=rel(tipR), dq_finger=dq_f,
                             dq_arm=float(np.abs(qa[:7] - qc[:7]).max()),
                             depth=float(np.array(L["depth"][max(0, idx(t0)):max(1, idx(t1))])[:, k].max())))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(dict(clip=a.clip, planner=a.planner, notes=rows), open(Path(a.out) / f"{a.planner}_{a.clip}.json", "w"), default=float)
    print(a.clip, len(rows), "notes", sum(r["hit"] for r in rows), "hit")


if __name__ == "__main__":
    main()
