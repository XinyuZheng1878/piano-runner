"""Video of a Shadow-hand controller playing one clip. Key colours: green = wanted and pressed, red = pressed but not
wanted, yellow = wanted but not pressed. usage (from piano-runner/code):
  PYTHONPATH=omnipiano-setup:controller-baseline:shadow-plan $PY shadow-plan/render_play.py <clip> <out.mp4> [module:Class] ['{cfg}'] [label]
"""
import json, sys, importlib
import numpy as np, imageio, mujoco
import seg_env as E
from PIL import Image, ImageDraw, ImageFont

clip_i, out = int(sys.argv[1]), sys.argv[2]
mod, cls = (sys.argv[3] if len(sys.argv) > 3 else "phrase3:Phrase3").split(":")
cfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
label = sys.argv[5] if len(sys.argv) > 5 else ""
clip = json.load(open("controller-baseline/out/clips.json"))["clips"][clip_i]
ctl = getattr(importlib.import_module(mod), cls)(**cfg)
env = E.make_seg_env([clip], seed=0, weights={"wrong_penalty": 0, "prepos": 0, "smooth": 0, "idle_lift": 0}, finger_ahead=True)
env.reset(); ctl.reset(env); task = E.inner_task(env); ph = ctl.ph; m = ph.model.ptr; d = ph.data.ptr
kg = ph.bind(task.piano._key_geoms); gid = np.array(kg.element_id); base = m.geom_rgba[gid].copy()
m.vis.global_.offwidth = max(m.vis.global_.offwidth, 854); m.vis.global_.offheight = max(m.vis.global_.offheight, 480)
r = mujoco.Renderer(m, 480, 854)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [0.05, 0.0, 0.03]; cam.distance = 0.85; cam.azimuth = 180; cam.elevation = -62
try:
    font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22)
except Exception:
    font = ImageFont.load_default()
frames = []; tp = fp = fn = 0; done = False; sub = 4
while not done:
    want = task._goal_state[0][:-1] > 0.5
    a = ctl.act()
    _, _, te, tr, _ = env.step(a); done = te or tr
    on = np.asarray(task.piano.activation, bool)
    tp += int((on & want).sum()); fp += int((on & ~want).sum()); fn += int((~on & want).sum())
    rgba = base.copy()
    rgba[on & want] = [0.1, 0.8, 0.2, 1]; rgba[on & ~want] = [0.9, 0.1, 0.1, 1]; rgba[~on & want] = [1.0, 0.85, 0.1, 1]
    m.geom_rgba[gid] = rgba
    r.update_scene(d, cam); img = Image.fromarray(r.render())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    ImageDraw.Draw(img).text((12, 8), f"{label}   F1 {f1:.2f}   绿=弹对  红=错按  黄=该弹没响", font=font, fill=(255, 255, 255))
    frames += [np.asarray(img)] * sub   # 20 Hz control -> repeat to slow down 4x... keep real time below
imageio.mimsave(out, frames[::sub], fps=int(round(1 / ctl.dt)), quality=8)
print(json.dumps(dict(f1=round(f1, 4), frames=len(frames) // sub)))
