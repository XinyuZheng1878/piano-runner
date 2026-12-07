"""Per clip: hand positions plan2 needs, and notes whose hand move cannot finish in time at the arm speed limit."""
import json, sys, math, numpy as np
import rm75_env as E, plan2 as Q
clips = json.load(open(sys.argv[1]))["clips"]; out = []
for ci in map(int, sys.argv[3:]):
    g = E.make_seg_env([clips[ci]], seed=0); pl = Q.Planner2(g)
    T = len(pl.task._notes); r = dict(clip=ci, nps=clips[ci]["notes_per_s"])
    for side in ("right", "left"):
        notes = [n for n in Q.assign(pl, side, Q.P.hand_notes(pl.task, side)) if n["finger"] >= 0]
        segs = []
        for n in sorted(notes, key=lambda n: n["t0"]):
            s = segs[-1] if segs else None
            if s and s["fk"].get(n["finger"], n["key"]) == n["key"] and max(s["lo"], n["lo"]) <= min(s["hi"], n["hi"]):
                s["fk"][n["finger"]] = n["key"]; s["lo"] = max(s["lo"], n["lo"]); s["hi"] = min(s["hi"], n["hi"]); s["last_on"] = n["t0"]; s["n"] += 1
            else:
                segs.append(dict(fk={n["finger"]: n["key"]}, lo=n["lo"], hi=n["hi"], t0=n["t0"], last_on=n["t0"], n=1))
        late = 0
        for i in range(1, len(segs)):
            # lateral distance between hand anchors / arm speed: ~0.15 rad per step; use anchor shift at ~0.5 m reach
            d = abs(0.5 * (segs[i]["lo"] + segs[i]["hi"]) - 0.5 * (segs[i - 1]["lo"] + segs[i - 1]["hi"]))
            need = math.ceil(d / (0.15 * 0.45))  # steps: lateral speed ~ 0.15 rad x 0.45 m per step
            avail = segs[i]["t0"] - segs[i - 1]["last_on"] - 1
            if need > avail:
                late += segs[i]["n"]
        r[side] = dict(notes=len(notes), positions=len(segs), late_notes=late)
    out.append(r)
json.dump(out, open(sys.argv[2], "w"))
