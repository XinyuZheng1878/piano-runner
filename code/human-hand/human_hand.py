"""A simulated human hand for MuJoCo, built from 21 hand keypoints (MediaPipe / HaMeR order):
0 wrist; thumb 1 CMC 2 MCP 3 IP 4 tip; index 5 MCP 6 PIP 7 DIP 8 tip; middle 9-12; ring 13-16; pinky 17-20.

Same joint layout as the FürElise / Kumar-Todorov hand (27 DoF per hand):
  wrist: 3 slides + 3 hinges (root moves freely in space, PD driven)
  fingers 2-5: MCP flexion + abduction, PIP flexion, DIP flexion
  thumb: CMC flexion + abduction + rotation, MCP flexion, IP flexion
Capsules between keypoints; a site at every fingertip; one position actuator per joint.
Bone lengths come from the person's rest-pose keypoints (rest_keypoints), so each pianist gets their own hand.

Hand frame (right hand, rest pose): fingers along +x, thumb towards +y, palm normal -z (palm down).
The left hand is the mirror image (y -> -y), built from its own keypoints.
"""
import numpy as np

FINGERS = {"th": [1, 2, 3, 4], "ff": [5, 6, 7, 8], "mf": [9, 10, 11, 12], "rf": [13, 14, 15, 16], "lf": [17, 18, 19, 20]}
FINGER_ORDER = ["th", "ff", "mf", "rf", "lf"]
TIP_IDS = [4, 8, 12, 16, 20]


def default_rest_keypoints():
    """An average adult right hand, flat, in metres (hand frame)."""
    k = np.zeros((21, 3))
    mcp = {"ff": (0.094, 0.026), "mf": (0.096, 0.006), "rf": (0.091, -0.012), "lf": (0.083, -0.029)}
    seg = {"ff": (0.045, 0.026, 0.022), "mf": (0.050, 0.031, 0.024), "rf": (0.047, 0.029, 0.024), "lf": (0.037, 0.021, 0.021)}
    for f, ids in FINGERS.items():
        if f == "th":
            continue
        x, y = mcp[f]; k[ids[0]] = (x, y, 0.0)
        for j, L in zip(ids[1:], seg[f]):
            k[j] = k[j - 1] + (L, 0, 0)
    d = np.array([np.cos(np.radians(40)), np.sin(np.radians(40)), 0.0])
    k[1] = (0.022, 0.022, -0.008)
    k[2] = k[1] + 0.045 * d; k[3] = k[2] + 0.032 * d; k[4] = k[3] + 0.028 * d
    return k


def _frame(x_dir, up=np.array([0.0, 0.0, 1.0])):
    """Rotation whose x axis is x_dir and whose z axis is as close as possible to `up`."""
    x = x_dir / np.linalg.norm(x_dir)
    z = up - x * (up @ x); z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def _quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def _f(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


# joint ranges (rad): flexion is positive (fingers curl towards the palm, i.e. down)
# a pianist's stretch: finger spread up to ~29 deg, thumb rotation (opposition) up to ~69 deg
RANGES = {"mcp_flex": (-0.35, 1.6), "mcp_abd": (-0.5, 0.5), "pip": (0.0, 1.9), "dip": (0.0, 1.4),
          "cmc_flex": (-0.6, 0.9), "cmc_abd": (-0.6, 0.9), "cmc_rot": (-1.2, 1.2), "th_mcp": (-0.3, 1.5), "th_ip": (-0.4, 1.4)}
RADIUS = {"th": (0.0105, 0.0095, 0.0085), "ff": (0.0095, 0.0085, 0.0078), "mf": (0.0098, 0.0088, 0.008),
          "rf": (0.0092, 0.0083, 0.0076), "lf": (0.0085, 0.0076, 0.007)}


def hand_xml(side="rh", rest=None, kp_finger=3.0, kp_wrist_rot=40.0, kp_wrist_pos=800.0, density=1100.0):
    """MJCF (string) of one hand. side 'rh' or 'lh'. rest: (21,3) right-hand-frame keypoints (mirror is applied for lh)."""
    k = default_rest_keypoints() if rest is None else np.asarray(rest, float).copy()
    if side == "lh":
        k[:, 1] *= -1
    p = side + "_"
    up = np.array([0.0, 0.0, 1.0])
    geoms = []  # palm capsules
    for a, b in [(0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17), (0, 1)]:
        geoms.append(f'<geom class="{p}hand" type="capsule" fromto="{_f(k[a])} {_f(k[b])}" size="0.011"/>')
    geoms.append(f'<geom class="{p}hand" type="box" pos="{_f((k[0] + k[9]) / 2 + [0, 0, 0.002])}" size="0.04 0.035 0.011"/>')
    chains = []
    for f in FINGER_ORDER:
        ids = FINGERS[f]; r = RADIUS[f]
        if f == "th":
            names = [("cmc", [("cmc_flex", "0 1 0"), ("cmc_abd", "0 0 1"), ("cmc_rot", "1 0 0")]),
                     ("mcp", [("th_mcp", "0 1 0")]), ("ip", [("th_ip", "0 1 0")])]
        else:
            names = [("mcp", [("mcp_flex", "0 1 0"), ("mcp_abd", "0 0 1")]), ("pip", [("pip", "0 1 0")]), ("dip", [("dip", "0 1 0")])]
        xml, close = "", ""
        parent_R, parent_pos = np.eye(3), k[0]
        for s, (jn, jdefs) in enumerate(names):
            a, b = k[ids[s]], k[ids[s + 1]]
            R = _frame(b - a, up)
            rel_pos = parent_R.T @ (a - parent_pos); rel_R = parent_R.T @ R
            L = np.linalg.norm(b - a)
            js = "".join(f'<joint name="{p}{f}_{jt}" class="{p}{jt}" axis="{ax}"/>' for jt, ax in jdefs)
            # mirror: flip abduction / rotation axes for the left hand so + means the same anatomical motion
            if side == "lh":
                js = js.replace('axis="0 0 1"', 'axis="0 0 -1"').replace('axis="1 0 0"', 'axis="-1 0 0"')
            xml += (f'<body name="{p}{f}_{jn}" pos="{_f(rel_pos)}" quat="{_f(_quat(rel_R))}">{js}'
                    f'<geom class="{p}hand" type="capsule" fromto="0 0 0 {L:.6g} 0 0" size="{r[s]:.4g}"/>')
            close += "</body>"
            parent_R, parent_pos = R, a
            if s == len(names) - 1:
                xml += f'<site name="{p}{f}_tip" pos="{L:.6g} 0 0" size="0.004" rgba="1 0 0 1"/>'
        chains.append(xml + close)
    joints = [f"{p}{f}_{jt}" for f in FINGER_ORDER for jt in
              (["cmc_flex", "cmc_abd", "cmc_rot", "th_mcp", "th_ip"] if f == "th" else ["mcp_flex", "mcp_abd", "pip", "dip"])]
    root = [f"{p}tx", f"{p}ty", f"{p}tz", f"{p}rx", f"{p}ry", f"{p}rz"]
    defaults = "".join(
        f'<default class="{p}{jt}"><joint range="{lo} {hi}" damping="0.05" armature="0.001"/>'
        f'<position kp="{kp_finger}" ctrlrange="{lo} {hi}" forcerange="-3 3"/></default>'
        for jt, (lo, hi) in RANGES.items())
    acts = ""
    for f in FINGER_ORDER:
        for jt in (["cmc_flex", "cmc_abd", "cmc_rot", "th_mcp", "th_ip"] if f == "th" else ["mcp_flex", "mcp_abd", "pip", "dip"]):
            acts += f'<position name="{p}{f}_{jt}" joint="{p}{f}_{jt}" class="{p}{jt}"/>'
    for j, ax, kind in zip(root, ["1 0 0", "0 1 0", "0 0 1"] * 2, ["slide"] * 3 + ["hinge"] * 3):
        kpv = kp_wrist_pos if kind == "slide" else kp_wrist_rot
        rng = "-1 1" if kind == "slide" else "-3.1416 3.1416"
        acts += (f'<position name="{j}" joint="{j}" kp="{kpv}" kv="{kpv * 0.1:.4g}" ctrlrange="{rng}" '
                 f'forcerange="{"-200 200" if kind == "slide" else "-20 20"}"/>')
    root_j = "".join(f'<joint name="{j}" type="{kind}" axis="{ax}" damping="{5 if kind == "slide" else 0.5}" '
                     f'range="{"-1 1" if kind == "slide" else "-3.1416 3.1416"}"/>'
                     for j, ax, kind in zip(root, ["1 0 0", "0 1 0", "0 0 1"] * 2, ["slide"] * 3 + ["hinge"] * 3))
    return f"""<mujoco model="{side}_human_hand">
  <compiler angle="radian"/>
  <default>
    <default class="{p}hand"><geom contype="1" conaffinity="2" density="{density}" rgba="0.87 0.72 0.6 1" friction="1 0.005 0.0001" condim="3" solref="0.004 1" solimp="0.5 0.95 0.004"/></default>
    {defaults}
  </default>
  <worldbody>
    <body name="{p}root">
      {root_j}
      <body name="{p}wrist">
        {''.join(geoms)}
        {''.join(chains)}
      </body>
    </body>
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>"""


def joint_names(side):
    p = side + "_"
    out = [p + j for j in ("tx", "ty", "tz", "rx", "ry", "rz")]
    for f in FINGER_ORDER:
        out += [f"{p}{f}_{jt}" for jt in (["cmc_flex", "cmc_abd", "cmc_rot", "th_mcp", "th_ip"] if f == "th"
                                          else ["mcp_flex", "mcp_abd", "pip", "dip"])]
    return out
