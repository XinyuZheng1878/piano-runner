"""Physics replay of a fitted take, rendered from a calibrated real camera (pressed keys light up green), as mp4.
usage: python recon/render_take.py <calib.json> <fit.npz> <CAM_x> <out.mp4> [--fps 29.76]"""
import argparse, json, os, sys
import numpy as np, cv2, mujoco
sys.path.insert(0, os.path.dirname(__file__))
import replay as R

ap = argparse.ArgumentParser(); ap.add_argument("calib"); ap.add_argument("fit"); ap.add_argument("cam"); ap.add_argument("out")
ap.add_argument("--fps", type=float, default=29.76); a = ap.parse_args()
cal = json.load(open(a.calib))["cams"][a.cam]; F = np.load(a.fit)
sim = R.Sim(F["rest_rh"], F["rest_lh"], cam=cal)
rend = mujoco.Renderer(sim.m, cal["height"], cal["width"])
green = np.array([0.2, 0.85, 0.3, 1.0]); base = sim.m.geom_rgba[sim.key_g].copy()


class Colour:            # wraps the renderer: colour the pressed keys before each frame
    def update_scene(self, d, camera):
        rmax = np.array([R.KEY_MAX[bool(b)] for b in R.BLACK])
        on = np.abs(np.clip(d.qpos[sim.key_q], 0, rmax) - rmax) <= 0.00872665
        sim.m.geom_rgba[sim.key_g] = np.where(on[:, None], green, base)
        rend.update_scene(d, camera=camera)

    def render(self):
        return rend.render()


_, frames = sim.physical(F["qpos"], a.fps, Colour(), camera="real")
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (cal["width"], cal["height"]))
for fr in frames:
    vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
vw.release(); print(a.out, len(frames))
