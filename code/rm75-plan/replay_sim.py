"""Check an exported command file (export.py) by playing it open-loop in the sim: no policy, no plan, only the
recorded 20 Hz commands. The F1 must match the one export.py printed; if it does, the file alone reproduces the
performance and is what the real robot should receive.
  python rm75-plan/replay_sim.py --npz <prefix>.npz --clips <clips.json> --clip N
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "controller-baseline"))
import rm75_env as E

CH = list(range(11)) + list(range(15, 20))

ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True)
ap.add_argument("--clips", required=True); ap.add_argument("--offset", default="", help="calibration-error test: right-arm joint offsets, e.g. 1:0.005,2:-0.005 (joint numbers 1-7, rad)"); ap.add_argument("--clip", type=int, required=True)
a = ap.parse_args()
z = np.load(a.npz); C = z["commands"].copy(); sus = z["sustain"]
for kv in filter(None, a.offset.split(",")):
    j, v = kv.split(":"); C[:, int(j) - 1] += float(v)
c = json.load(open(a.clips))["clips"][a.clip]
os.environ.pop("RM75_PLAN", None)
g = E.make_seg_env([c], seed=7, sequential=True, fingering="ot", lead=0.5)
g.reset(seed=7); g.sampler._i = 0; g.reset(); task = g.task  # reset holds home for SETTLE steps (rows 0..SETTLE)
tp = fp = fn = 0
for i in range(int(z["settle_rows"]), len(C)):
    r = C[i]
    t47 = np.r_[r[0:7], r[7:27][CH], r[27:34], r[34:54][CH], sus[i - E.SETTLE]]
    want = task._goal_state[0][:-1] > 0.5
    ts = g._env.step(t47)
    on = np.asarray(task.piano.activation, bool)
    tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
    if ts.last(): break
p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
print(json.dumps(dict(replay_f1=round(2 * p * rc / max(p + rc, 1e-9), 4), export_f1=round(float(z["f1"]), 4), tp=tp, fp=fp, fn=fn)))
