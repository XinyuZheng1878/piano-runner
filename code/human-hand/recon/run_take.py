"""One take end to end: 2D keypoints (per camera) -> 3D hands -> simulated hand poses -> replay vs MIDI.

usage: python recon/run_take.py <calib.json> <take_dir_with_meta_and_mid> <kp_dir> <out_dir> [--cams CAM_1 CAM_3 CAM_5] [--render]
kp_dir holds CAM_x.npz from vision/kp2d.py.  Camera frames are matched by their perf_ns clock in meta.json
(reference = first camera listed).
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import triangulate as T
import fit_hand as F
import replay as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib"); ap.add_argument("take"); ap.add_argument("kp"); ap.add_argument("out")
    ap.add_argument("--cams", nargs="+", default=None, help="default: the cameras in the calibration file"); ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.take, "meta.json")))
    calib = json.load(open(a.calib)); a.cams = a.cams or sorted(calib["cams"])
    clocks = {c: R.frame_clock(meta, c) for c in a.cams}
    t_ref, fps = clocks[a.cams[0]]
    offsets = {c: int(round((t_ref - clocks[c][0]) * fps)) for c in a.cams}      # frame of cam c matching ref frame 0
    kps = {c: dict(np.load(os.path.join(a.kp, f"{c}.npz"))) for c in a.cams}
    tri = T.run(calib, kps, offsets)
    np.savez_compressed(os.path.join(a.out, "tri.npz"), **tri)
    fit = F.fit(tri["X"])
    np.savez_compressed(os.path.join(a.out, "fit.npz"), **fit)
    midi = glob.glob(os.path.join(a.take, "*.mid"))[0]
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "replay.py"), os.path.join(a.out, "fit.npz"), midi,
           os.path.join(a.out, "replay.json"), "--meta", os.path.join(a.take, "meta.json"), "--cam", a.cams[0]]
    if a.render:
        cmd += ["--render", os.path.join(a.out, "sim.mp4")]
    subprocess.run(cmd, check=True)
    rep = json.load(open(os.path.join(a.out, "replay.json")))
    summary = dict(offsets=offsets, ok_left=float(tri["ok"][:, 0].mean()), ok_right=float(tri["ok"][:, 1].mean()),
                   reproj_px_median=float(np.nanmedian(tri["err"])), ik_err_mm_median=float(np.nanmedian(fit["err"]) * 1000),
                   kinematic_f1=rep["kinematic"]["f1"], physical_f1=rep["physical"]["f1"], best_offset_s=rep["best_offset_s"])
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1); print(json.dumps(summary))


if __name__ == "__main__":
    main()
