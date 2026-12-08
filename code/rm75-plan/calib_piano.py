"""用右臂本身当尺子，量出真钢琴相对右臂的位置，和仿真里的位置比。

曲子文件只有在钢琴和仿真里位置一致时才按得准（沿键盘约 2 毫米、高低约 3 毫米、前后约 5 毫米以内）。
不用把钢琴摆这么准：大致摆好，然后
  1. python3 calib_piano.py record C4   先给右手发起始手型，提示后把右臂切到拖动示教（或点动），
     把食指指尖最低处轻放在 C4 白键上：左右居中、离琴键前沿约 1 厘米、碰到键面但不按下去；
     手离开机械臂、按回车，程序读 1 秒关节角。再对 E4、G4、C5 各做一次（至少 3 个键）。
  2. python3 calib_piano.py solve        算出钢琴偏了多少、往哪挪，或者说明已在允许范围内。

需要右臂驱动（/right_arm/joint_states）；发起始手型需要右手驱动（/cb_right_hand_control_cmd）。
程序不会给机械臂发任何运动指令。真机右臂底座比仿真多转了 90 度：读到的第 1 关节先减 90 度再计算（--j1-offset）；手装歪了约 28 度，第 7 关节先加 28 度（--j7-offset）。记录存在 calib_points.json，结果在 calib_result.json；
如果选择不挪钢琴、按实际位置重新生成曲子，把 calib_result.json 发回即可。
方向都以"站在机械臂处面向钢琴"为准：往高音 = 往高音键那边；远离机械臂 = 往钢琴里面；高 = 往上。
"""
import argparse, json, math, sys, time
import numpy as np

MODEL = {"links":[{"pos":[0.0,0.0,0.2405],"quat":[1.0,0.0,0.0,0.0]},{"pos":[0.0,0.0,0.0],"quat":[0.707105,-0.707108,0.0,0.0]},{"pos":[0.0,-0.256,0.0],"quat":[0.707105,0.707108,0.0,0.0]},{"pos":[0.0,0.0,0.0],"quat":[0.707105,-0.707108,0.0,0.0]},{"pos":[0.0,-0.21,0.0],"quat":[0.707105,0.707108,0.0,0.0]},{"pos":[0.0,0.0,0.0],"quat":[0.707105,-0.707108,0.0,0.0]},{"pos":[0.0,-0.1845,0.0],"quat":[0.707105,0.707108,0.0,0.0]}],"tool":[0.052048,0.031929,0.232573],"home_q":[-1.012053,-1.563615,0.444499,-2.025731,-2.501035,-2.105326,-0.15502],"keys":{"21":[-0.86925,0.44,-0.01999],"22":[-0.8575,0.5,-0.00747],"23":[-0.84575,0.44,-0.01999],"24":[-0.82225,0.44,-0.01999],"25":[-0.81,0.5,-0.00747],"26":[-0.79875,0.44,-0.01999],"27":[-0.7865,0.5,-0.00747],"28":[-0.77525,0.44,-0.01999],"29":[-0.75175,0.44,-0.01999],"30":[-0.7395,0.5,-0.00747],"31":[-0.72825,0.44,-0.01999],"32":[-0.716,0.5,-0.00747],"33":[-0.70475,0.44,-0.01999],"34":[-0.6925,0.5,-0.00747],"35":[-0.68125,0.44,-0.01999],"36":[-0.65775,0.44,-0.01999],"37":[-0.6455,0.5,-0.00747],"38":[-0.63425,0.44,-0.01999],"39":[-0.622,0.5,-0.00747],"40":[-0.61075,0.44,-0.01999],"41":[-0.58725,0.44,-0.01999],"42":[-0.575,0.5,-0.00747],"43":[-0.56375,0.44,-0.01999],"44":[-0.5515,0.5,-0.00747],"45":[-0.54025,0.44,-0.01999],"46":[-0.528,0.5,-0.00747],"47":[-0.51675,0.44,-0.01999],"48":[-0.49325,0.44,-0.01999],"49":[-0.481,0.5,-0.00747],"50":[-0.46975,0.44,-0.01999],"51":[-0.4575,0.5,-0.00747],"52":[-0.44625,0.44,-0.01999],"53":[-0.42275,0.44,-0.01999],"54":[-0.4105,0.5,-0.00747],"55":[-0.39925,0.44,-0.01999],"56":[-0.387,0.50003,-0.00874],"57":[-0.37575,0.44,-0.01999],"58":[-0.3635,0.5,-0.00746],"59":[-0.35225,0.44,-0.01999],"60":[-0.32875,0.44,-0.01999],"61":[-0.3165,0.5,-0.00747],"62":[-0.30525,0.44,-0.01999],"63":[-0.293,0.5,-0.00747],"64":[-0.28175,0.44,-0.01999],"65":[-0.25825,0.44,-0.01999],"66":[-0.246,0.5,-0.00747],"67":[-0.23475,0.44,-0.01999],"68":[-0.2225,0.5,-0.00747],"69":[-0.21125,0.44,-0.01999],"70":[-0.199,0.5,-0.00747],"71":[-0.18775,0.44,-0.01999],"72":[-0.16425,0.44,-0.01999],"73":[-0.152,0.5,-0.00747],"74":[-0.14075,0.44,-0.01999],"75":[-0.1285,0.5,-0.00777],"76":[-0.11725,0.44,-0.01999],"77":[-0.09375,0.44,-0.01999],"78":[-0.0815,0.5,-0.00747],"79":[-0.07025,0.44,-0.01999],"80":[-0.058,0.5,-0.00747],"81":[-0.04675,0.44,-0.01999],"82":[-0.0345,0.5,-0.00747],"83":[-0.02325,0.44,-0.01999],"84":[0.00025,0.44,-0.01999],"85":[0.0125,0.5,-0.00747],"86":[0.02375,0.44,-0.01999],"87":[0.036,0.5,-0.00747],"88":[0.04725,0.44,-0.01999],"89":[0.07075,0.44,-0.01999],"90":[0.083,0.5,-0.00747],"91":[0.09425,0.44,-0.01999],"92":[0.1065,0.5,-0.00747],"93":[0.11775,0.44,-0.01999],"94":[0.13,0.5,-0.00747],"95":[0.14125,0.44,-0.01999],"96":[0.16475,0.44,-0.01999],"97":[0.177,0.5,-0.00747],"98":[0.18825,0.44,-0.01999],"99":[0.2005,0.5,-0.00747],"100":[0.21175,0.44,-0.01999],"101":[0.23525,0.44,-0.01999],"102":[0.2475,0.5,-0.00747],"103":[0.25875,0.44,-0.01999],"104":[0.271,0.5,-0.00747],"105":[0.28225,0.44,-0.01999],"106":[0.2945,0.5,-0.00747],"107":[0.30575,0.44,-0.01999],"108":[0.32925,0.44,-0.01999]}}
READY_HAND = [142, 198, 197, 197, 196, 251, 93, 127, 129, 93, 126, 0, 0, 0, 0, 131, 100, 101, 102, 103]
J7_OFFSET_DEG = -28.0  # real right-arm joint 7 = sim joint 7 + this: the real hand is mounted rolled ~28 deg vs the sim
J1_OFFSET_DEG = 90.0  # real right-arm joint 1 = sim joint 1 + this: the real base is mounted turned 90 deg vs the sim
TOL = dict(along=2.0, height=3.0, depth=5.0)  # mm / deg; from sim replays with a shifted piano
NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KEYS = {int(k): np.array(v) for k, v in MODEL["keys"].items()}
WHITE = {m for m in KEYS if m % 12 in NOTE.values()}


def midi(name):
    s = name.strip().upper()
    if s.isdigit():
        return int(s)
    n = NOTE[s[0]] + (1 if "#" in s else 0); octave = int(s.lstrip("ABCDEFG#"))
    return 12 * (octave + 1) + n


def key_name(m):
    return ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][m % 12] + str(m // 12 - 1)


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fk(q):
    """Index fingertip contact point (hand in its start shape) in the right arm base frame, metres."""
    R = np.eye(3); p = np.zeros(3)
    for L, a in zip(MODEL["links"], q):
        c, s = math.cos(a), math.sin(a)
        p = p + R @ np.array(L["pos"]); R = R @ _qmat(L["quat"]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return p + R @ np.array(MODEL["tool"])


def words(v, pos, neg):
    return f"{pos} {abs(v):.1f} 毫米" if v >= 0.05 else (f"{neg} {abs(v):.1f} 毫米" if v <= -0.05 else "0")


def describe(d):  # d = measured - sim, base frame, metres
    return (f"沿键盘：{words(d[0] * 1000, '往高音', '往低音')}；前后：{words(d[1] * 1000, '远离机械臂', '靠近机械臂')}；"
            f"高低：{words(d[2] * 1000, '高', '低')}")


def fit(P, Rf):
    """Measured points P vs sim reference points Rf (n x 3): yaw about the vertical axis + shift, at the centroid."""
    cp, cr = P.mean(0), Rf.mean(0)
    a, b = Rf[:, :2] - cr[:2], P[:, :2] - cp[:2]
    spread = np.ptp(Rf[:, 0])
    yaw = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()) if len(P) >= 2 and spread > 0.05 else 0.0
    c, s = math.cos(yaw), math.sin(yaw); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    shift = cp - cr
    res = P - (cr + (Rf - cr) @ Rz.T + shift)
    tilt = np.polyfit(Rf[:, 0], P[:, 2] - Rf[:, 2], 1)[0] if len(P) >= 3 and spread > 0.05 else 0.0
    return yaw, shift, res, tilt, cr


def load_points(path):
    try:
        return json.load(open(path))["points"]
    except FileNotFoundError:
        return []


def record(a):
    m = midi(a.key)
    if m not in WHITE or m not in KEYS:
        sys.exit(f"{a.key}：请用白键，例如 C4 E4 G4 C5")
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    rclpy.init(); node = Node("rm75_piano_calib"); qs = []
    node.create_subscription(JointState, "/right_arm/joint_states", lambda msg: qs.append(list(msg.position[:7])), 10)
    if not a.no_hand:
        pub = node.create_publisher(JointState, "/cb_right_hand_control_cmd", 10)
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        msg = JointState(); msg.position = [float(v) for v in READY_HAND]; pub.publish(msg)
        print("右手已发送起始手型，等待 1.5 秒")
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
    if a.hand_only:
        node.destroy_node(); rclpy.shutdown(); return
    input(f"把食指指尖最低处轻放在 {key_name(m)} 上（左右居中、离琴键前沿约 1 厘米、不要按下去），"
          "手离开机械臂后按回车 ")
    qs.clear(); end = time.monotonic() + a.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node(); rclpy.shutdown()
    if len(qs) < 5:
        sys.exit("收不到 /right_arm/joint_states：右臂驱动启动了吗？")
    Q = np.array(qs)
    if Q.std(0).max() > 0.002:
        sys.exit("记录时机械臂在动：手离开机械臂、等它停稳后重新记录")
    q = Q.mean(0)
    q[0] -= math.radians(a.j1_offset); q[6] -= math.radians(a.j7_offset)  # into the sim's joint frame
    far = np.abs(q - np.array(MODEL["home_q"])).max()
    if far > 0.8 and not a.force:
        sys.exit(f"有关节离仿真起始姿态差了 {far:.2f} 弧度（肘或腕可能翻到另一侧了）。"
                 "请从起始姿态附近够到这个键；确认没问题可加 --force")
    d = fk(q) - KEYS[m]
    print(f"{key_name(m)}：指尖比仿真里这个键的位置 —— {describe(d)}")
    pts = [p for p in load_points(a.file) if p["key"] != m] + [dict(key=m, q=q.round(6).tolist(), j1_offset_deg=a.j1_offset, j7_offset_deg=a.j7_offset, t=time.time())]
    json.dump(dict(points=pts), open(a.file, "w"), indent=1)
    print(f"已保存。{a.file} 里共 {len(pts)} 个键：{'、'.join(key_name(p['key']) for p in pts)}")


def solve(a):
    pts = load_points(a.file)
    if len(pts) < 2:
        sys.exit(f"只记录了 {len(pts)} 个键，至少要 3 个（例如 C4 E4 G4 C5）")
    P = np.array([fk(p["q"]) for p in pts]); Rf = np.array([KEYS[p["key"]] for p in pts])
    yaw, shift, res, tilt, cr = fit(P, Rf)
    print("各键（指尖比仿真里的键）：")
    for p, x, r in zip(pts, P, Rf):
        print(f"  {key_name(p['key']):4s} {describe(x - r)}")
    yd = math.degrees(yaw)
    print(f"\n真钢琴比仿真里的钢琴：\n  {describe(shift)}")
    print(f"  水平转了 {abs(yd):.2f} 度（高音一端{'更远离' if yd > 0 else '更靠近'}机械臂）")
    if len(pts) >= 3:
        print(f"  倾斜：每 30 厘米高音一端{'高' if tilt > 0 else '低'} {abs(tilt) * 300:.1f} 毫米")
    worst = np.abs(res).max() * 1000
    print(f"  各键之间最大不一致 {worst:.1f} 毫米（越小说明量得越准）")
    # predicted offset at every white key the songs use (C4..C5), translation + turn together
    c, s_ = math.cos(yaw), math.sin(yaw); Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    song = np.array([KEYS[m] for m in range(60, 73) if m in WHITE])
    disp = np.abs(cr + (song - cr) @ Rz.T + shift - song).max(0) * 1000
    print(f"  换算到曲子用到的 C4–C5 各键，最大偏差：沿键盘 {disp[0]:.1f}、前后 {disp[1]:.1f}、高低 {disp[2]:.1f} 毫米"
          f"（允许 {TOL['along']:.0f} / {TOL['depth']:.0f} / {TOL['height']:.0f}）")
    ok = disp[0] <= TOL["along"] and disp[1] <= TOL["depth"] and disp[2] <= TOL["height"]
    turn_matters = abs(yaw) * np.ptp(song[:, 0]) * 1000 > 1.0
    if worst > 3:
        odd = key_name(pts[int(np.argmax(np.abs(res).max(1)))]["key"])
        print(f"\n各键之间差了 3 毫米以上，结果不可信：{odd} 和其他键对不上"
              f"（差半个键以上多半是放错了键），把它仔细重新记录一次：python3 calib_piano.py record {odd}")
    elif ok:
        print("\n在允许范围内：曲子文件可以直接用。")
    else:
        print("\n超出允许范围。二选一：")
        print(f"  1. 挪钢琴（不要挪机械臂）：{describe(-shift)}"
              + (f"，再以 C4–C5 中间为轴反方向转 {abs(yd):.2f} 度" if turn_matters else "") + "，然后重新记录、重新计算；")
        print("  2. 不挪，把 calib_result.json 发回来，按这个位置重新生成曲子文件。")
    json.dump(dict(points=pts, shift_m=shift.round(5).tolist(), yaw_deg=round(yd, 3), tilt=round(float(tilt), 5),
                   residual_mm=round(worst, 2), within_tolerance=bool(ok and worst <= 3), centroid_ref=cr.round(5).tolist(),
                   sim_shift=",".join(f"{v:.5f}" for v in [*shift, yd, *cr])),
              open(a.out, "w"), indent=1)
    print(f"结果已保存到 {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record the arm pose with the index fingertip on a white key")
    r.add_argument("key", nargs="?", default="C4", help="white key, e.g. C4 (= MIDI 60), E4, G4, C5")
    r.add_argument("--file", default="calib_points.json"); r.add_argument("--seconds", type=float, default=1.0)
    r.add_argument("--no-hand", action="store_true", help="do not send the start hand shape")
    r.add_argument("--hand-only", action="store_true", help="only send the start hand shape, record nothing")
    r.add_argument("--force", action="store_true")
    r.add_argument("--j1-offset", type=float, default=J1_OFFSET_DEG, help="real joint 1 minus sim joint 1, degrees")
    r.add_argument("--j7-offset", type=float, default=J7_OFFSET_DEG, help="real joint 7 minus sim joint 7, degrees")
    s = sub.add_parser("solve", help="compute the piano offset from the recorded keys")
    s.add_argument("--file", default="calib_points.json"); s.add_argument("--out", default="calib_result.json")
    a = ap.parse_args()
    record(a) if a.cmd == "record" else solve(a)


if __name__ == "__main__":
    main()
