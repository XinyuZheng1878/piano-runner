"""Play an exported piece (export.py: 20 Hz arm joint + L20 channel commands) on the real RM75 + L20.

Uses the team's ROS 2 drivers as started by rm_piano_player's rm_75_dual_l20_piano_real.launch.py (or rm_bringup +
rm_l20_driver), but WITHOUT the MIDI player node:
  arm:  /<side>_arm/rm_driver/movej_canfd_cmd  (rm_ros_interfaces/Jointpos, rad, streamed at 100 Hz, linear
        interpolation between the 20 Hz rows)      state: /<side>_arm/joint_states
  hand: /cb_<side>_hand_control_cmd (sensor_msgs/JointState, 20 positions 0-255), one command per row.
        The L20 driver accepts one command in flight; with --written-topic the player waits for its write
        confirmation and skips stale rows instead of queueing, so the driver never faults on "busy".

Safety (defaults are the safe ones):
  * without --execute nothing is published: it prints what would be sent (duration, joint ranges, speeds);
  * --slow 4 plays 4x slower (time scale), --lift 0.08 raises the arm (joint 2 +0.08 rad = the sim's home before
    lowering, ~4 cm above the keys), --no-press keeps the fingers at their start pose. First run: --lift 0.08
    --no-press --slow 4, then lower lift / speed step by step;
  * the arm must already be near the first row (<= --max-start rad per joint) and is ramped there over --ramp s;
  * tracking error above --max-err rad, a missing joint_states, or Ctrl-C stops the arm stream (the controller
    holds the last point) and sends the hands back to their start pose.
Joint 1 of the right arm is offset by +90 deg (--j1-offset): the real right base is turned 90 deg vs the sim.
Joint 7 of the right arm is offset by -28 deg (--j7-offset): the real hand is mounted rolled ~28 deg vs the sim.
Only the sides that move in the file are commanded (right-hand pieces leave the left arm and hand alone).

  python3 play_real.py ode_best.csv                 # dry run
  python3 play_real.py ode_best.csv --execute --lift 0.08 --no-press --slow 4
"""
import argparse, csv, sys, time
import numpy as np

ARM = {"right": slice(0, 7), "left": slice(27, 34)}
HAND = {"right": slice(7, 27), "left": slice(34, 54)}
DT = 0.05
J1_OFFSET_DEG = {"right": 90.0, "left": 0.0}  # real joint 1 = file joint 1 + this (real right base is turned 90 deg vs the sim)
J7_OFFSET_DEG = {"right": -28.0, "left": 0.0}  # real joint 7 = file joint 7 + this (real hand is mounted rolled vs the sim)


def load(path):
    if path.endswith(".npz"):
        return np.load(path)["commands"].astype(float)
    with open(path) as fh:
        rows = list(csv.reader(fh))
    return np.array([[float(v) for v in r[1:]] for r in rows[1:]])


def prepare(C, a):
    C = C.copy()
    sides = [s for s in ("right", "left") if np.ptp(C[:, ARM[s]], 0).max() > 1e-3 or np.ptp(C[:, HAND[s]], 0).max() > 5]
    if a.side != "auto":
        sides = [a.side] if a.side != "both" else ["right", "left"]
    for s in sides:
        C[:, ARM[s].start] += np.radians(a.j1_offset if a.j1_offset is not None else J1_OFFSET_DEG[s])
        C[:, ARM[s].start + 6] += np.radians(a.j7_offset if a.j7_offset is not None else J7_OFFSET_DEG[s])
        C[:, ARM[s].start + 1] += a.lift
        if a.no_press:
            C[:, HAND[s]] = C[0, HAND[s]]
    return C, sides


def report(C, sides, a):
    dur = (len(C) - 1) * DT * a.slow
    print(f"rows {len(C)}  playback {dur:.1f} s (x{a.slow} slower)  sides {sides}  lift {a.lift} rad  no_press {a.no_press}"
          f"  joint1 offset {[a.j1_offset if a.j1_offset is not None else J1_OFFSET_DEG[s] for s in sides]} deg"
          f"  joint7 offset {[a.j7_offset if a.j7_offset is not None else J7_OFFSET_DEG[s] for s in sides]} deg")
    for s in sides:
        arm, hand = C[:, ARM[s]], C[:, HAND[s]]
        v = np.abs(np.diff(arm, axis=0)).max(0) / (DT * a.slow)
        print(f"  {s} arm  min {np.round(arm.min(0), 3)}\n           max {np.round(arm.max(0), 3)}\n"
              f"           peak speed rad/s {np.round(v, 2)} (max {v.max():.2f})")
        used = [i for i in range(20) if np.ptp(hand[:, i]) > 0.5]
        print(f"  {s} hand channels moving {used}, range {hand.min():.0f}-{hand.max():.0f}, "
              f"peak change/row {np.abs(np.diff(hand, axis=0)).max():.0f}")
    if any(np.any(np.abs(C[:, ARM[s]]) > 3.2) for s in sides):
        sys.exit("arm target beyond +-3.2 rad: wrong file or units")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file"); ap.add_argument("--execute", action="store_true")
    ap.add_argument("--side", default="auto", choices=["auto", "right", "left", "both"])
    ap.add_argument("--slow", type=float, default=4.0); ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--no-press", action="store_true")
    ap.add_argument("--j1-offset", type=float, default=None, help="degrees added to arm joint 1 (default: right 90, left 0)")
    ap.add_argument("--log", default="auto", help="CSV of commanded vs measured arm joints per control tick ('auto' = play_log_<file>_<time>.csv, 'none' = off)")
    ap.add_argument("--j7-offset", type=float, default=None, help="degrees added to arm joint 7 (default: right -28, left 0)")
    ap.add_argument("--ramp", type=float, default=5.0); ap.add_argument("--max-start", type=float, default=0.3)
    ap.add_argument("--max-err", type=float, default=0.2); ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--written-topic", default="", help="L20 driver ~/command_written topic for write gating, e.g. /l20_dual_rs485_driver/right/command_written")
    a = ap.parse_args()
    assert a.slow >= 1.0, "--slow below 1 would play faster than the sim"
    C, sides = prepare(load(a.file), a)
    report(C, sides, a)
    if not a.execute:
        print("dry run: nothing sent (add --execute)"); return

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from rm_ros_interfaces.msg import Jointpos

    class Player(Node):
        def __init__(self):
            super().__init__("rm75_l20_file_player")
            self.arm_pub = {s: self.create_publisher(Jointpos, f"/{s}_arm/rm_driver/movej_canfd_cmd", 10) for s in sides}
            self.hand_pub = {s: self.create_publisher(JointState, f"/cb_{s}_hand_control_cmd", 10) for s in sides}
            self.q = {s: None for s in sides}; self.q_t = {s: 0.0 for s in sides}
            for s in sides:
                self.create_subscription(JointState, f"/{s}_arm/joint_states", lambda m, s=s: self._js(s, m), 10)
            self.pending = False
            if a.written_topic:
                self.create_subscription(JointState, a.written_topic, lambda m: setattr(self, "pending", False), 10)

        def _js(self, s, m):
            self.q[s] = np.array(m.position[:7], float); self.q_t[s] = time.monotonic()

        def arm(self, s, q):
            m = Jointpos(); m.joint = [float(v) for v in q]; m.follow = False; m.expand = 0.0; m.dof = 7
            self.arm_pub[s].publish(m)

        def hand(self, s, h):
            if a.written_topic and self.pending:
                return False
            m = JointState(); m.header.stamp = self.get_clock().now().to_msg(); m.position = [float(round(v)) for v in h]
            self.hand_pub[s].publish(m); self.pending = bool(a.written_topic); return True

    rclpy.init(); node = Player()

    def spin(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.002)

    LOG = []
    log_path = None if a.log == "none" else (a.log if a.log != "auto" else
               f"play_log_{a.file.rsplit('/', 1)[-1].rsplit('.', 1)[0]}_{time.strftime('%Y%m%d_%H%M%S')}.csv")

    def log(phase, row, s, cmd, hand_row):
        if log_path and node.q[s] is not None:
            LOG.append([time.monotonic(), phase, row, s, *np.round(cmd, 5), *np.round(node.q[s], 5), *np.round(hand_row)])

    def save_log():
        if log_path and LOG:
            with open(log_path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t", "phase", "row", "side"] + [f"cmd_j{j}" for j in range(1, 8)] + [f"meas_j{j}" for j in range(1, 8)]
                           + [f"hand_cmd{c}" for c in range(20)])
                w.writerows(LOG)
            print(f"log: {log_path} ({len(LOG)} rows; joint 1/7 include the real-robot offsets)")

    def stop(reason):
        save_log()
        print("STOP:", reason)
        for s in sides:
            node.pending = False; node.hand(s, C[0, HAND[s]])
        spin(0.3); node.destroy_node(); rclpy.shutdown(); sys.exit(1 if reason != "done" else 0)

    spin(1.0)
    for s in sides:
        if node.q[s] is None:
            stop(f"no /{s}_arm/joint_states")
        d = np.abs(node.q[s] - C[0, ARM[s]]).max()
        print(f"{s} arm start distance {d:.3f} rad")
        if d > a.max_start:
            stop(f"{s} arm is {d:.2f} rad from the first row (> --max-start {a.max_start}); move it to home first")
    try:
        # ramp from the current pose to row 0, hands to row 0
        q0 = {s: node.q[s].copy() for s in sides}
        for s in sides:
            node.hand(s, C[0, HAND[s]])
        n = int(a.ramp * a.rate)
        for i in range(1, n + 1):
            for s in sides:
                node.arm(s, q0[s] + (C[0, ARM[s]] - q0[s]) * i / n)
                log("ramp", 0, s, q0[s] + (C[0, ARM[s]] - q0[s]) * i / n, C[0, HAND[s]])
            spin(1.0 / a.rate)
        spin(1.0)
        # playback
        row_t = DT * a.slow; t0 = time.monotonic(); last_row = -1
        while True:
            t = (time.monotonic() - t0) / row_t
            i = int(t)
            if i >= len(C) - 1:
                break
            f = t - i
            for s in sides:
                cmd = C[i, ARM[s]] * (1 - f) + C[i + 1, ARM[s]] * f
                node.arm(s, cmd)
                log("play", i, s, cmd, C[i, HAND[s]])
                if time.monotonic() - node.q_t[s] > 0.5:
                    stop(f"{s} joint_states stale")
                lag = C[max(i - 2, 0), ARM[s]]  # the arm may trail the stream by a few rows
                err = min(np.abs(node.q[s] - cmd).max(), np.abs(node.q[s] - lag).max())
                if err > a.max_err:
                    stop(f"{s} arm tracking error {err:.3f} rad at row {i}")
            if i != last_row:
                for s in sides:
                    node.hand(s, C[i, HAND[s]])
                last_row = i
            spin(1.0 / a.rate)
        for s in sides:
            node.arm(s, C[-1, ARM[s]])
        spin(1.0)
        stop("done")
    except KeyboardInterrupt:
        stop("Ctrl-C")


if __name__ == "__main__":
    main()
