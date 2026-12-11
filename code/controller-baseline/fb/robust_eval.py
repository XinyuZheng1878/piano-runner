"""Real-robot input check for FB checkpoints: the same eval as train_fb.evaluate (unseen segments, tracking z,
deterministic actor), with the policy's observation degraded the way a real robot would see it. Paired per segment
against the clean run. Read-only on the run dirs (ckpt copied first).

obs blocks (piano_env.FBView): q 0:52 | dq*10 52:104 | key depth 104:192 | sustain 192 | fingertips 193:223 | prev action 223:268
variants
  clean
  keys_onoff      key block = sounding on/off (what MIDI gives) instead of continuous depth
  keys_onoff_d1   same, one control step (50 ms) late
  keys_zero       no key input at all
  noise           joint encoders: N(0, 0.5 deg) on angles, N(0, 0.5 mm) on the rails; dq recomputed by differencing
                  the noisy angles; fingertips N(0, 2 mm) (FK from noisy angles + model error)
  lat1, lat2      the whole obs is 1 / 2 control steps old
  real            keys_onoff_d1 + noise + lat1
  alat1           actions reach the robot one control step late; lat1_alat1 both
A checkpoint trained with --keys-onoff gets on/off keys in every variant (its clean input).
usage: python fb/robust_eval.py --run DIR [--run DIR ...] --eval-clips out/eval_clips.json --out x.json [--envs 8]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from fb.diag_demo import load_agent
from fb.piano_env import VecPianoEnv

VARIANTS = {
    "clean": {}, "keys_onoff": dict(keys="onoff"), "keys_onoff_d1": dict(keys="onoff", key_delay=1),
    "keys_zero": dict(keys="zero"), "noise": dict(noise=True), "lat1": dict(lat=1), "lat2": dict(lat=2),
    "real": dict(keys="onoff", key_delay=1, noise=True, lat=1),
    "alat1": dict(act_lat=1), "lat1_alat1": dict(lat=1, act_lat=1),
}
Q_SIG, RAIL_SIG, TIP_SIG = np.deg2rad(0.5), 0.0005, 0.002


class Pert:
    def __init__(self, v, rail_idx, seed):
        self.v, self.rail_idx = v, rail_idx; self.rng = np.random.default_rng(seed); self.reset()

    def reset(self):
        self.prev_q = None; self.ach_buf = []; self.obs_buf = []

    def __call__(self, obs, ach):
        v = self.v; o = obs.astype(np.float64).copy()
        if v.get("keys") == "onoff":
            self.ach_buf.append(ach.copy()); d = v.get("key_delay", 0)
            o[104:192] = self.ach_buf[max(0, len(self.ach_buf) - 1 - d)]
            self.ach_buf = self.ach_buf[-4:]
        elif v.get("keys") == "zero":
            o[104:192] = 0
        if v.get("noise"):
            sig = np.full(52, Q_SIG); sig[self.rail_idx] = RAIL_SIG
            q = o[0:52] + self.rng.normal(0, 1, 52) * sig
            o[52:104] = 0 if self.prev_q is None else (q - self.prev_q) * 10.0
            self.prev_q = q; o[0:52] = q
            o[193:223] += self.rng.normal(0, TIP_SIG, 30)
        self.obs_buf.append(o); L = v.get("lat", 0)
        out = self.obs_buf[max(0, len(self.obs_buf) - 1 - L)]
        self.obs_buf = self.obs_buf[-4:]
        return out.astype(np.float32)


def rail_indices():
    """positions of forearm_tx / forearm_ty in the 52 hand joints (lh 0:26, rh 26:52)"""
    import seg_env as E
    clips = json.load(open("out/clips.json"))["clips"]
    env = E.make_seg_env([clips[0]], seed=0); env.reset(); t = E.inner_task(env)
    idx = []
    for base, h in ((0, t.hands[1]), (26, t.hands[0])):   # FBView: S_LH first, then S_RH
        names = [j.name for j in h.joints]
        idx += [base + i for i, n in enumerate(names) if "forearm" in n]
    assert len(idx) == 4, idx
    return idx


def run_eval(agent, venv, clips, v, rail_idx, seed=0, keys_onoff=False):
    v = dict(v)
    if keys_onoff and v.get("keys") in (None, "onoff"):
        v.setdefault("keys", "onoff")
    n = venv.n; abuf = [[] for _ in range(n)]; L_a = v.get("act_lat", 0); lists = [list(range(i, len(clips), n)) for i in range(n)]
    venv.set_eval([[clips[k] for k in l] for l in lists]); st = venv.reset()
    pert = [Pert(v, rail_idx, seed * 100 + i) for i in range(n)]
    ach = np.zeros((n, 88)); k = [0] * n; cnt = np.zeros((len(clips), 3))
    while any(k[i] < len(lists[i]) for i in range(n)):
        obs = np.stack([pert[i](st["obs"][i], ach[i]) for i in range(n)])
        z = agent.track_z(st["score"])
        acts = agent.act(obs, st["score"], z, mean=True)
        for i in range(n):
            abuf[i].append(acts[i]); abuf[i] = abuf[i][-(L_a + 1):]
        outs = venv.step(np.stack([abuf[i][0] for i in range(n)]))
        for i, o in enumerate(outs):
            ach[i] = o["ach"]
            if k[i] >= len(lists[i]):
                continue
            cnt[lists[i][k[i]]] += o["stats"]
            if o["done"]:
                k[i] += 1; pert[i].reset(); ach[i] = 0; abuf[i] = []
        st = dict(obs=np.stack([o.get("reset_obs", o["obs"]) for o in outs]),
                  score=np.stack([o.get("reset_score", o["score"]) for o in outs]))
    f = []
    for tp, fp, fn in cnt:
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1); f.append(2 * p * r / max(p + r, 1e-9))
    return np.array(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True); ap.add_argument("--eval-clips", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--variants", default=",".join(VARIANTS)); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    clips = json.load(open(a.eval_clips))["clips"]; rail_idx = rail_indices()
    venv = VecPianoEnv([[c] for c in clips[:a.envs]], seed=0)
    res = {}
    for run in a.run:
        agent, cfg, steps = load_agent(run, a.device); name = Path(run).name
        res[name] = dict(steps=steps, f1={})
        for vn in a.variants.split(","):
            t0 = time.time(); f = run_eval(agent, venv, clips, VARIANTS[vn], rail_idx, keys_onoff=bool(getattr(cfg, "keys_onoff", False)))
            res[name]["f1"][vn] = [round(float(x), 4) for x in f]
            d = f - np.array(res[name]["f1"]["clean"]) if "clean" in res[name]["f1"] else f * 0
            print(f"{name} {steps} {vn:14s} F1 {f.mean():.3f}  vs clean {d.mean():+.3f} (worse on {int((d < -0.01).sum())}/{len(f)})  {time.time() - t0:.0f}s", flush=True)
            json.dump(res, open(a.out, "w"))
    venv.close()


if __name__ == "__main__":
    main()
