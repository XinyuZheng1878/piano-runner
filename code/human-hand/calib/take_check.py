"""Did a camera move during a session?  For every take and camera: median frame, keyboard.fit seeded from the session
calibration, and the largest keyboard-corner shift (px) vs the session calibration.

usage: python calib/take_check.py <data_root> <session> <calib.json> <out.tsv> [--workers N] [--frames 15]
out.tsv: take  cam  shift_px  dark_ok  bright_ok   (one row per take x camera, in take order)
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np


def check(job):
    import keyboard as KB                                 # cv2 only where frames are read (tests import override alone)
    from session_calib import median_frame, video
    take, cam, cal, frames = job
    p = video(take, cam)
    im = median_frame(p, frames) if p else None
    if im is None:
        return cam, None
    r, t, f = np.array(cal["rvec"]), np.array(cal["tvec"]), cal["f"]
    ct = KB.fit(im, KB.project(KB.CORNERS, r, t, f, im.shape), f0=f, fix_f=True, n_starts=8, jitter=3.0)
    shift = float(np.abs(KB.project(KB.CORNERS, np.array(ct["rvec"]), np.array(ct["tvec"]), f, im.shape)
                         - KB.project(KB.CORNERS, r, t, f, im.shape)).max())
    return cam, (shift, ct["dark_ok"], ct["bright_ok"], ct)


def override(ct, session_cam, min_ok=(0.95, 0.85)):
    """The take's own fit when it is a good keyboard fit (same rules as the session gate), else None (drop the camera)."""
    if ct["dark_ok"] >= min_ok[0] and ct["bright_ok"] >= min_ok[1]:
        out = dict(session_cam); out.update({k: ct[k] for k in ("rvec", "tvec", "dark_ok", "bright_ok") if k in ct})
        return out
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("session"); ap.add_argument("calib"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--frames", type=int, default=15)
    ap.add_argument("--overrides", help="write <session>.takes.json for batch.py: takes whose camera moved > --min_shift px")
    ap.add_argument("--min_shift", type=float, default=3.0)
    a = ap.parse_args()
    cal = json.load(open(a.calib))["cams"]
    takes = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(a.root, a.session, "**", "*.mid"), recursive=True))
    def start(t):          # recording order: meta.json wall clock when present, else by name
        try:
            return (0, json.load(open(os.path.join(t, "meta.json")))["timing"]["wall_start_ms"], "")
        except (OSError, ValueError, KeyError, TypeError):
            return (1, 0, os.path.basename(t))
    takes.sort(key=start)
    jobs = [(t, c, cal[c], a.frames) for t in takes for c in sorted(cal)]
    ov = {}
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        f.write("take\tcam\tshift_px\tdark_ok\tbright_ok\n")
        for (t, c, _, _), (_, r) in zip(jobs, pool.imap(check, jobs)):
            rel = os.path.relpath(t, a.root)
            f.write(f"{rel}\t{c}\t" + ("\t\t\n" if r is None else f"{r[0]:.2f}\t{r[1]:.3f}\t{r[2]:.3f}\n")); f.flush()
            if r is not None and r[0] > a.min_shift:
                ov.setdefault(rel, {})[c] = override(r[3], cal[c])
    if a.overrides:
        json.dump(dict(session=a.session, min_shift_px=a.min_shift, takes=ov), open(a.overrides, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
