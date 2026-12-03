"""Piano (RoboPianist model, same keys as OmniPiano) + two simulated human hands.

Piano frame: keys along +y (A0 at -y), key length along x, player sits at +x, fingers point to -x.
Hands are attached with a 180 deg yaw so the hand frame (fingers +x) points into the keys.
"""
import numpy as np
from dm_control import mjcf
from robopianist.models.piano import piano_mjcf
import human_hand as H

HAND_Z = 0.12   # rest height of the wrist above the floor of the piano model


def build(rest_rh=None, rest_lh=None, rh_y=0.25, lh_y=-0.25, x=0.16, **hand_kw):
    piano = piano_mjcf.build(add_actuators=False)
    piano.model = "piano"
    root = mjcf.RootElement(model="human_piano")
    root.option.timestep = 0.002
    root.option.integrator = "implicitfast"
    root.visual.headlight.ambient = (0.5, 0.5, 0.5)
    root.worldbody.add("light", pos=(0.4, 0, 1.2), dir=(-0.3, 0, -1))
    root.worldbody.add("geom", type="plane", size=(2, 2, 0.1), rgba=(0.3, 0.3, 0.32, 1), contype=0, conaffinity=0)
    root.attach(piano)
    hands = {}
    for side, rest, y in (("rh", rest_rh, rh_y), ("lh", rest_lh, lh_y)):
        h = mjcf.from_xml_string(H.hand_xml(side, rest, **hand_kw))
        site = root.worldbody.add("site", name=f"{side}_mount", pos=(x, y, HAND_Z), euler=(0, 0, np.pi), size=(0.001,) * 3)
        site.attach(h); hands[side] = h
    cam = root.worldbody.add("camera", name="front", pos=(0.62, 0.0, 0.42), xyaxes=(0, 1, 0, -0.6, 0, 0.8))
    return root, hands


def physics(**kw):
    root, hands = build(**kw)
    return mjcf.Physics.from_mjcf_model(root), root, hands
