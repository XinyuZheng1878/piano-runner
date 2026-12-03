"""Render the fitted simulated hands from a calibrated camera's viewpoint and blend them over the real frame.

usage: python recon/overlay.py <calib.json> <fit.npz> <CAM_x> <out.jpg> frame_index:image.jpg [...] [--offset k]
(frame_index = row of fit.npz; image = that camera's frame at frame_index + offset)
"""
import argparse, json, os, sys
import numpy as np, cv2, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scene


def add_camera(root, cal, name="real"):
    R = cv2.Rodrigues(np.array(cal["rvec"]))[0]; t = np.array(cal["tvec"])
    pos = -R.T @ t
    xa, ya = R[0], -R[1]                    # OpenCV (x right, y down, z forward) -> MuJoCo (x right, y up, -z forward)
    fovy = np.degrees(2 * np.arctan(cal["height"] / 2 / cal["f"]))
    root.worldbody.add("camera", name=name, pos=pos, xyaxes=np.concatenate([xa, ya]), fovy=fovy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib"); ap.add_argument("fit"); ap.add_argument("cam"); ap.add_argument("out"); ap.add_argument("pairs", nargs="+")
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    cal = json.load(open(a.calib))["cams"][a.cam]; F = np.load(a.fit)
    root, _ = scene.build(rest_rh=F["rest_rh"], rest_lh=F["rest_lh"]); add_camera(root, cal)
    from dm_control import mjcf
    ph = mjcf.Physics.from_mjcf_model(root); m, d = ph.model.ptr, ph.data.ptr
    r = mujoco.Renderer(m, cal["height"], cal["width"]); tiles = []
    for p in a.pairs:
        i, img = p.split(":", 1); i = int(i)
        d.qpos[:] = F["qpos"][i]; mujoco.mj_forward(m, d)
        r.update_scene(d, camera="real"); sim = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        real = cv2.imread(img)
        tiles.append(np.hstack([real, cv2.addWeighted(real, 0.45, sim, 0.55, 0), sim]))
    cv2.imwrite(a.out, np.vstack(tiles))


if __name__ == "__main__":
    main()
