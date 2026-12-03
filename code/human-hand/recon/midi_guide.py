"""MIDI-guided correction of the 3D hands (in the spirit of FürElise's MIDI-guided refinement, first step):
a constant offset per hand, so that at every note onset the fingertip closest to the sounding key is centred on it
across the keyboard (y) and its pad is down at the key's pressed surface (z).  Only half of the notes (even onsets)
are used to fit; the other half are kept to report a held-out error.

Constant offsets fix the systematic part (the 2D "fingertip" point is the end of the finger, above the pad; the
keyboard-based calibration can be biased in height); per-frame errors remain.
"""
import numpy as np

KEY_Y = None
PAD = 0.007            # fingertip keypoint -> pad
TOP = {False: 0.0225, True: 0.035}
TRAVEL = {False: 0.010, True: 0.008}
BLACK = np.array([((k + 9) % 12) in (1, 3, 6, 8, 10) for k in range(88)])


def key_y():
    global KEY_Y
    if KEY_Y is None:
        import os, sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../calib"))
        import keyboard
        KEY_Y = keyboard.Y
    return KEY_Y


def onset_matches(X, ts, notes, lag=0.05):
    """For each note: (hand, finger, frame, key) of the fingertip nearest to the key across the keyboard."""
    Y = key_y(); tips = X[:, :, [4, 8, 12, 16, 20]]; out = []
    for n in notes:
        k = n.pitch - 21
        if not 0 <= k < 88:
            continue
        f = int(np.argmin(np.abs(ts - (n.start + lag))))
        T = tips[f].reshape(-1, 3)
        if np.isnan(T[:, 1]).all():
            continue
        i = int(np.nanargmin(np.abs(T[:, 1] - Y[k])))
        out.append((i // 5, i % 5, f, k))
    return out


def residuals(X, matches):
    Y = key_y(); tips = X[:, :, [4, 8, 12, 16, 20]]; r = []
    for h, fi, f, k in matches:
        p = tips[f, h, fi]
        target_z = TOP[bool(BLACK[k])] - TRAVEL[bool(BLACK[k])] + PAD
        r.append((h, Y[k] - p[1], target_z - p[2]))
    return np.array(r)


def fit_offsets(X, ts, notes, lag=0.05):
    """Returns offsets (2, 3) [left, right] in metres and a report (fit / held-out errors before and after)."""
    m = onset_matches(X, ts, notes, lag)
    fit_m, held_m = m[0::2], m[1::2]
    r = residuals(X, fit_m); off = np.zeros((2, 3))
    for h in (0, 1):
        rh = r[r[:, 0] == h]
        if len(rh) >= 5:
            off[h, 1] = np.median(rh[:, 1]); off[h, 2] = np.median(rh[:, 2])
    Xc = apply(X, off)
    rb, ra = residuals(X, held_m), residuals(Xc, held_m)
    rep = dict(offsets_mm=(off * 1000).round(1).tolist(), notes=len(m),
               heldout_abs_dy_mm_before=float(np.median(np.abs(rb[:, 1])) * 1000), heldout_abs_dy_mm_after=float(np.median(np.abs(ra[:, 1])) * 1000),
               heldout_abs_dz_mm_before=float(np.median(np.abs(rb[:, 2])) * 1000), heldout_abs_dz_mm_after=float(np.median(np.abs(ra[:, 2])) * 1000))
    return off, rep


def apply(X, off):
    return X + off[None, :, None, :]


CHAIN = {4: [(4, 1.0), (3, 0.6), (2, 0.25)], 8: [(8, 1.0), (7, 0.6), (6, 0.25)], 12: [(12, 1.0), (11, 0.6), (10, 0.25)],
         16: [(16, 1.0), (15, 0.6), (14, 0.25)], 20: [(20, 1.0), (19, 0.6), (18, 0.25)]}
TIP = [4, 8, 12, 16, 20]
WHITE_HALF, BLACK_HALF = 0.01125, 0.005
BLACK_FRONT = -0.075 + 0.09          # x of the black keys' front end


def refine(X, roll, clearance=0.003, smooth=2):
    """Per frame: the fingertip nearest each sounding key (one key per finger, greedy by distance) is moved onto it,
    pad at the pressed surface; every other fingertip over a key is lifted to `clearance` above it.  The finger's
    DIP / PIP follow part of the move.  roll (n, 88) bool, sounding keys per frame.
    Returns corrected X and the per-frame tip moves (n, 2, 5, 3)."""
    Y = key_y(); n = len(X); D = np.zeros((n, 2, 5, 3))
    for t in range(n):
        T = X[t][:, TIP]                                   # (2, 5, 3)
        if np.isnan(T).all():
            continue
        used = np.zeros((2, 5), bool)
        keys = np.where(roll[t])[0]
        pairs = []
        for k in keys:
            d = np.abs(T[..., 1] - Y[k]); d[np.isnan(d)] = np.inf
            for h, f in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
                pairs.append((d[h, f], k, h, f)); break
        for _, k, h, f in sorted(pairs):
            if used[h, f]:
                d = np.abs(T[..., 1] - Y[k]); d[np.isnan(d) | used] = np.inf
                if not np.isfinite(d).any():
                    continue
                h, f = np.unravel_index(np.argmin(d), d.shape)
            used[h, f] = True
            p = T[h, f]; b = bool(BLACK[k]); half = (BLACK_HALF if b else WHITE_HALF) - 0.002
            ty = np.clip(p[1], Y[k] - half, Y[k] + half)
            tx = min(p[0], BLACK_FRONT - 0.006) if b else p[0]
            tz = TOP[b] - TRAVEL[b] + PAD
            D[t, h, f] = (tx - p[0], ty - p[1], tz - p[2])
        for h in (0, 1):
            for f in range(5):
                if used[h, f] or np.isnan(T[h, f, 0]):
                    continue
                p = T[h, f]
                # highest key surface under this fingertip (black keys only cover the back part)
                k = int(np.argmin(np.abs(Y - p[1])))
                top = TOP[bool(BLACK[k])] if (BLACK[k] and abs(p[1] - Y[k]) < BLACK_HALF + 0.002 and p[0] < BLACK_FRONT) else TOP[False]
                need = top + clearance + PAD - p[2]
                if need > 0:
                    D[t, h, f, 2] = need
    if smooth:
        from scipy.ndimage import uniform_filter1d
        Dz = uniform_filter1d(D, size=2 * smooth + 1, axis=0, mode="nearest")
        # keep the exact press targets on sounding frames, smooth only the transitions
        D = np.where(np.abs(D).sum(-1, keepdims=True) > 0, D, Dz)
    Xc = X.copy()
    for f, tip in enumerate(TIP):
        for j, w in CHAIN[tip]:
            Xc[:, :, j] += w * D[:, :, f]
    return Xc, D
