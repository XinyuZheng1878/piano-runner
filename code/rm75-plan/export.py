"""Export a trained RM75+L20 piece (plan + residual policy) as the 20 Hz command sequence for the real robot.

Replays the run exactly like the training evaluation (same env settings from <run>/config.json, deterministic
policy) and records, every 50 ms control step, the targets actually sent to the simulated robot (after the
RM75 / L20 speed limits):
  right arm joint1..7 (rad), right L20 20-channel command (0-255), left arm joint1..7 (rad), left L20 20 channels.
Channels 11-14 are unused by the model and sent as 0, as in the sim (right_hand_piano_sim.yaml protocol).
Row 0 is the home pose; the first SETTLE+lead rows hold/approach home before the first note.

Also writes the keys the sim pressed and the score, so playback on the real robot can be checked against it.

Run with the same environment variables as training (ROBOT=rm75, RM75_PLAN, RM75_RES_*, RM75_SONGS, PIG_DIR).
  python rm75-plan/export.py --run <run dir> --clips <clips.json> --clip N --out <prefix>
Outputs <prefix>.npz and <prefix>.csv (one row per 50 ms step, header = channel names).
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "controller-baseline"))
import rm75_env as E
from stable_baselines3 import SAC
import train_ppo as TP

CH = tuple(range(11)) + tuple(range(15, 20))  # L20 channels driven by the 16 hand action entries


def full_cmd(hand16):
    c = np.zeros(20); c[list(CH)] = hand16; return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="ckpt.zip")
    ap.add_argument("--clips", required=True); ap.add_argument("--clip", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan-only", action="store_true", help="zero residual (the plan alone)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    weights = TP.REWARDS[cfg["reward"]]; env_kw = cfg["env_kw"]
    c = json.load(open(a.clips))["clips"][a.clip]
    g = E.make_seg_env([c], seed=7, weights=weights, sequential=True, finger_ahead=cfg["finger_ahead"], **env_kw)
    model = None if a.plan_only else SAC.load(os.path.join(a.run, a.ckpt), device="cpu")
    g.reset(seed=7); g.sampler._i = 0
    obs, _ = g.reset(); task = g.task
    rows = [g.home.copy()]; keys_on = []; keys_want = []
    done = False
    while not done:
        want = task._goal_state[0][:-1] > 0.5
        act = np.zeros(g.action_space.shape) if model is None else model.predict(obs, deterministic=True)[0]
        obs, r, te, tr, _ = g.step(act); done = te or tr
        rows.append(g.prev.copy())
        keys_on.append(np.asarray(task.piano.activation, bool).copy()); keys_want.append(want)
    T = np.array(rows); on = np.array(keys_on); wt = np.array(keys_want)
    tp, fp, fn = int((on & wt).sum()), int((on & ~wt).sum()), int((~on & wt).sum())
    p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1); f1 = 2 * p * rc / max(p + rc, 1e-9)
    # a side the plan never moves (one-hand piece) is held at home: the residual's small motions there do nothing
    # for the score but would move a real arm/hand for no reason
    if g.plan is not None:
        for sl in (np.r_[0:23], np.r_[23:46]):
            if np.ptp(g.plan[:, sl], 0).max() < 1e-9:
                T[:, sl] = T[0, sl]
    # SETTLE steps at home happen inside reset, before row 1: prepend them so the file starts at home and holds
    T = np.r_[np.repeat(T[:1], E.SETTLE, 0), T]
    names = [f"right_joint{i}" for i in range(1, 8)] + [f"right_l20_{i}" for i in range(20)] + \
            [f"left_joint{i}" for i in range(1, 8)] + [f"left_l20_{i}" for i in range(20)]
    out = np.stack([np.r_[t[0:7], full_cmd(t[7:23]), t[23:30], full_cmd(t[30:46])] for t in T])
    lead_rows = E.SETTLE + 1  # rows before the score clock starts (the score's own lead is inside the sim rows)
    np.savez(a.out + ".npz", commands=out, names=np.array(names), dt=0.05, keys_on=on, keys_want=wt,
             f1=f1, settle_rows=lead_rows, sustain=T[:, -1])
    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["t_s"] + names)
        for i, row in enumerate(out):
            w.writerow([f"{i * 0.05:.2f}"] + [f"{v:.5f}" if j < 7 or 27 <= j < 34 else f"{v:.1f}" for j, v in enumerate(row)])
    # speed check against the real limits (what the robot will be asked to do)
    d = np.abs(np.diff(out, axis=0)); arm = np.r_[0:7, 27:34]; hand = np.r_[7:27, 34:54]
    print(json.dumps(dict(clip=a.clip, name=c.get("name", c.get("file")), steps=len(out), seconds=round(len(out) * 0.05, 2),
                          f1=round(f1, 4), tp=tp, fp=fp, fn=fn,
                          max_arm_step_rad=round(float(d[:, arm].max()), 4), max_hand_step=round(float(d[:, hand].max()), 1))))


if __name__ == "__main__":
    main()
