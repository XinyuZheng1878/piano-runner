"""Calibrate the cameras of a new session from a reference session's clicks (same camera rig, maybe slightly moved).

For each camera: median frame of a few takes (hands move, the keyboard does not), then keyboard.fit seeded with the
reference session's corner clicks (focal length fixed to the reference value).  Takes from the start, middle and end of
the session are fitted separately too, to see whether a camera moved during the session.

usage: python calib/session_calib.py <data_root> <session> <ref.json> <out.json> --vis_dir DIR [--cams CAM_1 CAM_3 CAM_5]
"""
import argparse, glob, json, os
import numpy as np
import cv2
import keyboard as KB


def median_frame(path, n=40):
    v = cv2.VideoCapture(path); N = int(v.get(7)); fr = []
    for i in np.linspace(N * 0.05, N * 0.95, n).astype(int):
        v.set(1, int(i)); ok, f = v.read()
        if ok:
            fr.append(f)
    return np.median(np.stack(fr), 0).astype(np.uint8) if fr else None


def video(take, cam):
    for ext in ("mp4", "avi"):
        p = os.path.join(take, f"{cam}.{ext}")
        if os.path.exists(p):
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("session"); ap.add_argument("ref"); ap.add_argument("out")
    ap.add_argument("--vis_dir", required=True); ap.add_argument("--cams", nargs="+", default=None)
    a = ap.parse_args()
    ref = json.load(open(a.ref)); cams = a.cams or sorted(ref["cams"])
    takes = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(a.root, a.session, "**", "*.mid"), recursive=True))
    pick = {"start": takes[0], "middle": takes[len(takes) // 2], "end": takes[-1]}
    os.makedirs(a.vis_dir, exist_ok=True)
    out = dict(session=a.session, note=f"keyboard.fit seeded from {os.path.basename(a.ref)} clicks, focal fixed; median "
               f"frame of 3 takes (start/middle/end) per camera", cams={}, per_take={})
    for c in cams:
        rc = ref["cams"][c]; seeds = np.array(rc["seeds"]); f = rc["f"]
        imgs = {k: median_frame(video(t, c)) for k, t in pick.items()}
        allm = np.median(np.stack([im for im in imgs.values() if im is not None]), 0).astype(np.uint8)
        cal = KB.fit(allm, seeds, f0=f, fix_f=True); cal["seeds"] = seeds.tolist()
        out["cams"][c] = cal
        cv2.imwrite(os.path.join(a.vis_dir, f"{a.session}_{c}.jpg"), KB.draw(allm, cal), [cv2.IMWRITE_JPEG_QUALITY, 80])
        for k, im in imgs.items():
            if im is None:
                continue
            ct = KB.fit(im, KB.project(KB.CORNERS, np.array(cal["rvec"]), np.array(cal["tvec"]), f, im.shape), f0=f, fix_f=True, n_starts=8, jitter=3.0)
            shift = float(np.abs(KB.project(KB.CORNERS, np.array(ct["rvec"]), np.array(ct["tvec"]), f, im.shape)
                                 - KB.project(KB.CORNERS, np.array(cal["rvec"]), np.array(cal["tvec"]), f, im.shape)).max())
            out["per_take"].setdefault(c, {})[k] = dict(take=os.path.relpath(pick[k], a.root), dark_ok=ct["dark_ok"],
                                                      bright_ok=ct["bright_ok"], corner_shift_px=shift)
        print(c, {k: round(v, 3) for k, v in cal.items() if isinstance(v, float)}, out["per_take"].get(c), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
