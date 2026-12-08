"""How stiff is the real RM75 compared with the sim arm? (sim: position servo kp 250/250/180/180/120/120/80 N*m/rad,
critically damped; the planner's results move a lot with this: kp x1 -> F1 0.20, x30 -> 0.33.)

make  (any computer): writes a command file for play_real.py. Arm only, hands held still, hand in the air:
      from the start pose of the song file, joints 1, 2, 4, 6 one at a time:
        hold 2 s | step 2 deg, hold 1.5 s | step back, hold 1.5 s | quick move (j1 -0.15, j2 +0.2, j4 +0.2, j6 -0.1 rad,
        all away from the table) in 0.4 s (as fast as the piano moves), hold 1.5 s | back the same way, hold 1.5 s
      ~40 s in all. Played on the robot with
        python3 play_real.py 刚度测试_右臂.csv --execute --lift 0.08 --no-press --slow 1
      which logs commanded and measured joints (play_log_*.csv, 100 Hz commands, joint_states at 200 Hz).
fit   (Mac / sim): replays exactly the logged commands on the sim arm with kp x1, x3, x10, x30 (stiffer is unstable at the sim time step) and reports
      per joint, real vs each sim stiffness: time to 50 % of a step, overshoot, error 1 s after a step, peak
      tracking error in the quick moves; and which kp scale matches the real arm best (plus any pure time delay).
      With --song <npz> --log <play_log of a real key-press run> it also compares the arm error while keys are
      held vs while no key is held (does pressing keys push the real arm off, as it does in the sim?).

  python3 stiff_test.py make --song 小星星_右手_每拍0.5秒.npz --out 刚度测试_右臂.csv
  python stiff_test.py fit --log play_log_刚度测试_右臂_<time>.csv            (needs the sim: source diag/env.sh)
"""
import argparse, csv, json, math, os, sys
import numpy as np

DT = 0.05
JOINTS = (1, 2, 4, 6)
STEP = math.radians(2.0)
MOVE = {1: -0.15, 2: 0.2, 4: 0.2, 6: -0.1}   # rad, signed so the hand never goes down (j2/j4 + = up, j6 - = up)
MOVE_T = 0.4
J1_OFF, J7_OFF = math.radians(90.0), math.radians(-28.0)   # as play_real.py (right arm)


def make(a):
    z = np.load(a.song); C0 = z["commands"][0].copy()
    rows, marks = [C0.copy()], []

    def hold(sec, q):
        for _ in range(int(round(sec / DT))):
            r = C0.copy(); r[:7] = q; rows.append(r)

    def minjerk(q0, q1, sec):
        n = int(round(sec / DT))
        for i in range(1, n + 1):
            u = i / n; w = u ** 3 * (10 - 15 * u + 6 * u * u)
            r = C0.copy(); r[:7] = q0 + w * (q1 - q0); rows.append(r)

    q = C0[:7].copy(); hold(2.0, q)
    for j in JOINTS:
        e = np.zeros(7); e[j - 1] = 1; sg = math.copysign(1, MOVE[j])
        marks.append(dict(joint=j, kind="step+", row=len(rows), amp=sg * STEP)); hold(1.5, q + sg * STEP * e)
        marks.append(dict(joint=j, kind="step-", row=len(rows), amp=-sg * STEP)); hold(1.5, q)
        marks.append(dict(joint=j, kind="move+", row=len(rows))); minjerk(q, q + MOVE[j] * e, MOVE_T); hold(1.5, q + MOVE[j] * e)
        marks.append(dict(joint=j, kind="move-", row=len(rows))); minjerk(q + MOVE[j] * e, q, MOVE_T); hold(1.5, q)
    out = np.array(rows)
    names = [f"right_joint{i}" for i in range(1, 8)] + [f"right_l20_{i}" for i in range(20)] + \
            [f"left_joint{i}" for i in range(1, 8)] + [f"left_l20_{i}" for i in range(20)]
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["t_s"] + names)
        for i, row in enumerate(out):
            w.writerow([f"{i * DT:.2f}"] + [f"{v:.5f}" if j < 7 or 27 <= j < 34 else f"{v:.1f}" for j, v in enumerate(row)])
    np.savez(a.out.rsplit(".", 1)[0] + ".npz", commands=out, dt=DT, marks=json.dumps(marks))
    print(f"{a.out}: {len(out)} rows, {len(out) * DT:.0f} s; joints {JOINTS}: step {math.degrees(STEP):.0f} deg, quick moves {MOVE} rad in {MOVE_T} s")


# ------------------------------------------------------------------------------------------------ fit (sim)
def read_log(path, side="right"):
    with open(path) as fh:
        r = csv.reader(fh); head = next(r); rows = [x for x in r if x[3] == side]
    t = np.array([float(x[0]) for x in rows]); ph = np.array([x[1] for x in rows]); row = np.array([int(x[2]) for x in rows])
    cmd = np.array([[float(v) for v in x[4:11]] for x in rows]); meas = np.array([[float(v) for v in x[11:18]] for x in rows])
    return t - t[0], ph, row, cmd, meas


def to_sim(q, lift):
    q = q.copy(); q[:, 0] -= J1_OFF; q[:, 6] -= J7_OFF; q[:, 1] -= lift
    return q


def sim_track(g, t, cmd, scale, contact=False):
    """drive the sim right arm with cmd(t) (linear between log samples), arm kp x scale (damping ratio kept);
    returns qpos at the log times"""
    ph = g._env.physics; h = g.task.right_hand; b = ph.bind(h.actuators[:7]); J = ph.bind(h.joints[:7])
    kp0, kv0 = b.gainprm[:, 0].copy(), b.biasprm[:, 2].copy()
    ct, ca = ph.model.geom_contype.copy(), ph.model.geom_conaffinity.copy()
    try:
        b.gainprm[:, 0] = kp0 * scale; b.biasprm[:, 1] = -kp0 * scale; b.biasprm[:, 2] = kv0 * np.sqrt(scale)
        if not contact:
            ph.model.geom_contype[:] = 0; ph.model.geom_conaffinity[:] = 0
        J.qpos = cmd[0]; J.qvel = 0; b.ctrl = cmd[0]; ph.forward()
        dt = ph.model.opt.timestep; out = np.zeros_like(cmd); k = 0; tt = 0.0
        while k < len(t):
            i = min(np.searchsorted(t, tt, side="right"), len(t) - 1); i0 = max(i - 1, 0)
            f = 0 if i == i0 else np.clip((tt - t[i0]) / max(t[i] - t[i0], 1e-9), 0, 1)
            b.ctrl = cmd[i0] + f * (cmd[i] - cmd[i0])
            ph.step(); tt += dt
            while k < len(t) and t[k] <= tt:
                out[k] = J.qpos; k += 1
        return out
    finally:
        b.gainprm[:, 0] = kp0; b.biasprm[:, 1] = -kp0; b.biasprm[:, 2] = kv0
        ph.model.geom_contype[:] = ct; ph.model.geom_conaffinity[:] = ca


def step_metrics(t, cmd, q, j, t_on, amp):
    """time to 50 % (s), overshoot (% of step), |error| 1 s after the step (deg)"""
    i0 = np.searchsorted(t, t_on); base = q[max(i0 - 1, 0), j]; tgt = cmd[min(i0 + 20, len(t) - 1), j]
    seg = slice(i0, np.searchsorted(t, t_on + 1.4)); y = (q[seg, j] - base) / (tgt - base + 1e-12)
    ts = t[seg] - t_on
    t50 = float(ts[np.argmax(y >= 0.5)]) if (y >= 0.5).any() else float("nan")
    k1 = np.searchsorted(t, t_on + 1.0)
    return dict(t50_ms=round(1000 * t50, 0), overshoot_pct=round(100 * max(0.0, float(y.max()) - 1), 1),
                err_1s_deg=round(math.degrees(abs(q[min(k1, len(t) - 1), j] - cmd[min(k1, len(t) - 1), j])), 3))


def fit(a):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "controller-baseline"))
    import rm75_env as E
    from pathlib import Path
    t, ph_, row, cmd_r, meas_r = read_log(a.log)
    sel = ph_ == "play"; t, row, cmd_r, meas_r = t[sel] - t[sel][0], row[sel], cmd_r[sel], meas_r[sel]
    cmd, meas = to_sim(cmd_r, a.lift), to_sim(meas_r, a.lift)
    c = json.load(open(Path(E.__file__).parent / "out" / "clips.json"))["clips"][0]
    g = E.make_seg_env([c], seed=0); g.reset()
    scales = [float(s) for s in a.scales.split(",")]
    sims = {s: sim_track(g, t, cmd, s, contact=bool(a.song)) for s in scales}
    res = dict(log=a.log, scales=scales)
    if a.song:  # key-press run: error while keys are held vs no key held
        z = np.load(a.song); want = z["keys_want"]; sr = int(z["settle_rows"])
        held = np.array([0 <= r - sr < len(want) and bool(want[r - sr].any()) for r in row])
        moving = np.r_[False, np.abs(np.diff(cmd, axis=0)).max(1) > 1e-5]
        for name, m in (("real", meas), *[(f"sim_x{s:g}", sims[s]) for s in scales]):
            e = np.abs(m - cmd)
            res[name] = {grp: dict(median_deg=np.round(np.degrees(np.median(e[msk], 0)), 3).tolist(),
                                   p90_deg=np.round(np.degrees(np.percentile(e[msk], 90, 0)), 3).tolist())
                         for grp, msk in (("keys_held_arm_still", held & ~moving), ("no_key_arm_moving", ~held & moving))
                         if msk.sum() > 10}
        print(json.dumps(res, indent=1)); return
    marks = json.loads(str(np.load(a.test)["marks"])) if a.test else None
    if marks is None:
        sys.exit("--test <刚度测试_右臂.npz> is needed for the step analysis (or give --song for a key-press run)")
    t_row = lambda r: t[np.argmax(row >= r)] if (row >= r).any() else float("nan")
    table = []
    for mk in marks:
        j = mk["joint"] - 1; t_on = t_row(mk["row"] - 1)  # play_real ramps from row r-1 to row r
        if mk["kind"].startswith("step"):
            amp = mk["amp"]
            line = dict(joint=mk["joint"], kind=mk["kind"], real=step_metrics(t, cmd, meas, j, t_on, amp))
            for s in scales:
                line[f"x{s:g}"] = step_metrics(t, cmd, sims[s], j, t_on, amp)
        else:
            seg = slice(np.searchsorted(t, t_on), np.searchsorted(t, t_on + MOVE_T + 0.5))
            line = dict(joint=mk["joint"], kind=mk["kind"], real=dict(peak_err_deg=round(math.degrees(np.abs(meas[seg, j] - cmd[seg, j]).max()), 3)))
            for s in scales:
                line[f"x{s:g}"] = dict(peak_err_deg=round(math.degrees(np.abs(sims[s][seg, j] - cmd[seg, j]).max()), 3))
        table.append(line)
    # best scale per joint (and best pure delay of the real arm), by RMS of the measured trajectory around the tests
    best = {}
    for jn in JOINTS:
        j = jn - 1; rows_j = [mk["row"] for mk in marks if mk["joint"] == jn]
        seg = slice(np.searchsorted(t, t_row(rows_j[0]) - 0.2), np.searchsorted(t, t_row(rows_j[-1]) + 2.0))
        tt = t[seg]
        cand = []
        for s in scales:
            for d in np.arange(0, 0.205, 0.01):  # the real arm may simply run d seconds behind
                q_s = np.interp(tt - d, t, sims[s][:, j])
                cand.append((float(np.sqrt(np.mean((meas[seg, j] - q_s) ** 2))), s, round(float(d), 2)))
        r, s, d = min(cand)
        best[f"joint{jn}"] = dict(kp_scale=s, delay_s=d, rms_deg=round(math.degrees(r), 3))
    res.update(table=table, best=best)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--song", required=True); m.add_argument("--out", default="刚度测试_右臂.csv")
    f = sp.add_parser("fit"); f.add_argument("--log", required=True); f.add_argument("--test", help="the .npz written by make")
    f.add_argument("--song", help="song npz of a key-press run (error while keys held vs not)")
    f.add_argument("--lift", type=float, default=0.08, help="--lift used with play_real.py")
    f.add_argument("--scales", default="1,3,10,30")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else fit(a)


if __name__ == "__main__":
    main()
