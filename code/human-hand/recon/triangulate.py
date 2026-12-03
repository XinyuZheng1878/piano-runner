"""2D hand keypoints from several calibrated cameras -> 3D hand keypoints in the piano frame.

Per frame and keypoint: weighted DLT over the cameras whose detection is confident, with a leave-one-out check
(a camera whose ray disagrees by more than `thr` px is dropped), then gap filling + zero-phase low-pass in time.

usage: python recon/triangulate.py <calib.json> <out.npz> CAM_1=<kp.npz> CAM_3=<kp.npz> CAM_5=<kp.npz> [--offset CAM_x=frames ...]
Output npz: X (n, 2, 21, 3) [hand 0 = left, 1 = right, MediaPipe order, metres], ok (n, 2, 21), err (n, 2, 21) px,
ncam (n, 2, 21), Xraw (before smoothing).
"""
import argparse, json, itertools
import numpy as np
import cv2
from scipy.signal import butter, filtfilt

HANDS = {0: np.arange(91, 112), 1: np.arange(112, 133)}   # RTMW wholebody: left hand, right hand (the person's own)


def cam_matrices(calib):
    P = {}
    for name, c in calib["cams"].items():
        K = np.array([[c["f"], 0, c["cx"]], [0, c["f"], c["cy"]], [0, 0, 1.0]])
        R = cv2.Rodrigues(np.array(c["rvec"]))[0]
        P[name] = K @ np.hstack([R, np.array(c["tvec"]).reshape(3, 1)])
    return P


def dlt(Ps, uvs, ws):
    A = []
    for P, (u, v), w in zip(Ps, uvs, ws):
        A.append(w * (u * P[2] - P[0])); A.append(w * (v * P[2] - P[1]))
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def reproj(P, X):
    x = P @ np.append(X, 1.0)
    return x[:2] / x[2]


def triangulate_point(Ps, uvs, ws, thr):
    """Best subset (>= 2 cams) by max reprojection error; prefer more cameras when they agree within thr."""
    n = len(Ps); best = None
    for k in range(n, 1, -1):
        for sub in itertools.combinations(range(n), k):
            X = dlt([Ps[i] for i in sub], [uvs[i] for i in sub], [ws[i] for i in sub])
            if any((Ps[i] @ np.append(X, 1))[2] <= 0 for i in sub):
                continue
            e = max(np.linalg.norm(reproj(Ps[i], X) - uvs[i]) for i in sub)
            if e < thr and (best is None or len(sub) > len(best[2]) or (len(sub) == len(best[2]) and e < best[1])):
                best = (X, e, sub)
        if best is not None:
            return best
    return None


def run(calib, kps, offsets=None, score_min=0.3, thr=12.0, cutoff_hz=6.0, fps=30.0):
    P = cam_matrices(calib); names = [n for n in kps if n in P]; offsets = offsets or {}
    n = min(len(kps[c]["kp"]) - offsets.get(c, 0) for c in names)
    X = np.full((n, 2, 21, 3), np.nan); err = np.full((n, 2, 21), np.nan); ncam = np.zeros((n, 2, 21), int)
    for t in range(n):
        for h, idx in HANDS.items():
            for j, q in enumerate(idx):
                Ps, uvs, ws = [], [], []
                for c in names:
                    tt = t + offsets.get(c, 0)
                    s = kps[c]["score"][tt, q]
                    if s >= score_min:
                        Ps.append(P[c]); uvs.append(kps[c]["kp"][tt, q]); ws.append(float(s))
                if len(Ps) < 2:
                    continue
                r = triangulate_point(Ps, uvs, ws, thr)
                if r is not None:
                    X[t, h, j], err[t, h, j], ncam[t, h, j] = r[0], r[1], len(r[2])
    Xs = smooth(X, cutoff_hz, fps)
    return dict(X=Xs, Xraw=X, ok=~np.isnan(X[..., 0]), err=err, ncam=ncam)


def smooth(X, cutoff_hz, fps, max_gap=6):
    """Fill gaps up to max_gap frames linearly, then zero-phase Butterworth; longer gaps stay NaN."""
    out = X.copy(); n = len(X)
    b, a = butter(2, cutoff_hz / (fps / 2))
    t = np.arange(n)
    for h in range(X.shape[1]):
        for j in range(X.shape[2]):
            ok = ~np.isnan(X[:, h, j, 0])
            if ok.sum() < 10:
                continue
            filled = np.stack([np.interp(t, t[ok], X[ok, h, j, d]) for d in range(3)], 1)
            # mark long gaps
            bad = np.zeros(n, bool); run_start = None
            for i in range(n + 1):
                if i < n and not ok[i]:
                    run_start = i if run_start is None else run_start
                elif run_start is not None:
                    if i - run_start > max_gap or run_start == 0 or i == n:
                        bad[run_start:i] = True
                    run_start = None
            f = filtfilt(b, a, filled, axis=0) if n > 15 else filled
            f[bad] = np.nan; out[:, h, j] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib"); ap.add_argument("out"); ap.add_argument("cams", nargs="+")
    ap.add_argument("--offset", nargs="*", default=[]); ap.add_argument("--thr", type=float, default=12.0)
    a = ap.parse_args()
    calib = json.load(open(a.calib))
    kps = {}
    for s in a.cams:
        name, path = s.split("="); d = np.load(path); kps[name] = dict(kp=d["kp"], score=d["score"])
    offs = {s.split("=")[0]: int(s.split("=")[1]) for s in a.offset}
    r = run(calib, kps, offs, thr=a.thr)
    np.savez_compressed(a.out, **r)
    ok = r["ok"]
    print(json.dumps(dict(frames=len(ok), ok_left=float(ok[:, 0].mean()), ok_right=float(ok[:, 1].mean()),
                          err_median_px=float(np.nanmedian(r["err"])), cams3_frac=float((r["ncam"] == 3).mean()))))


if __name__ == "__main__":
    main()
