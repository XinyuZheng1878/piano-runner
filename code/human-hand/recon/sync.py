"""Timing for takes recorded without meta.json (sessions before 20261202).

Three unknowns, each found from the data:
- frames per second: the cameras run a little under their nominal 30 fps (20261202: 29.77).  First guess:
  (frames - 1) / duration of the microphone wav; then searched against the MIDI (in the older sessions the MIDI clock
  runs up to ~1 % off the video clock, so a constant shift alone leaves notes half a second off at the end).
- camera offsets: the cameras start within a few frames of each other.  For each camera the offset (vs the reference
  camera) with the smallest triangulation error of the hand keypoints is kept.
- MIDI clock: time of video frame 0 on the MIDI clock.  While a note sounds some fingertip sits on that key; the shift
  that brings the fingertips closest to the sounding keys is kept.
"""
import os, sys, wave
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import triangulate as T

TIPS = [4, 8, 12, 16, 20]
LAG = 0.04       # s: fingertips sit lowest on a key a little after the MIDI onset; measured on 20261202 takes with meta.json
JOINTS = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]          # wrist, knuckles, tips: well seen and spread over the hand


def wav_seconds(take_dir):
    for f in sorted(os.listdir(take_dir)):
        if f.lower().endswith(".wav"):
            try:
                with wave.open(os.path.join(take_dir, f)) as w:
                    return w.getnframes() / w.getframerate()
            except (wave.Error, EOFError, OSError):
                return None
    return None


def fps_from_wav(take_dir, n_frames, nominal=30.0):
    d = wav_seconds(take_dir)
    if not d:
        return nominal
    f = (n_frames - 1) / d
    return f if 27.0 < f < 31.0 else nominal


def _pairs_error(Pa, Pb, ka, kb, frames, oa, ob, score_min=0.3):
    """Median reprojection error (px) of the keypoints triangulated from two cameras, b shifted by ob - oa frames."""
    errs = []
    for t in frames:
        ta, tb = t + oa, t + ob
        if not (0 <= ta < len(ka["kp"]) and 0 <= tb < len(kb["kp"])):
            continue
        for j in JOINTS:
            for q in (91 + j, 112 + j):                    # left / right hand in the 133-point layout
                if ka["score"][ta, q] < score_min or kb["score"][tb, q] < score_min:
                    continue
                X = T.dlt([Pa, Pb], [ka["kp"][ta, q], kb["kp"][tb, q]], [1.0, 1.0])
                errs.append(max(np.linalg.norm(T.reproj(Pa, X) - ka["kp"][ta, q]), np.linalg.norm(T.reproj(Pb, X) - kb["kp"][tb, q])))
    return float(np.median(errs)) if len(errs) > 50 else np.inf


def camera_offsets(calib, kps, cams, search=4, n=250):
    """Frame offset of each camera vs cams[0] (frame t of the reference = frame t + offset of camera c)."""
    P = T.cam_matrices(calib); ref = cams[0]; m = min(len(kps[c]["kp"]) for c in cams)
    # frames where the hands move fastest in the reference camera: a wrong offset only shows while the hands move
    k = kps[ref]["kp"][:m, 91:133]; sc = kps[ref]["score"][:m, 91:133]
    v = np.zeros(m); v[1:-1] = np.nanmedian(np.where(sc[1:-1] > 0.3, np.linalg.norm(k[2:] - k[:-2], axis=-1), np.nan), 1)
    v[:search + 5] = v[m - search - 5:] = 0; v = np.nan_to_num(v)
    frames = np.sort(np.argsort(v)[::-1][:n])
    out = {ref: 0}; diag = {}
    for c in cams[1:]:
        e = {o: _pairs_error(P[ref], P[c], kps[ref], kps[c], frames, 0, o) for o in range(-search, search + 1)}
        out[c] = int(min(e, key=e.get)); diag[c] = {int(k): round(v, 2) for k, v in e.items()}
    return out, diag


def key_points():
    """(88, 3) points on the key tops (piano frame), y/z only matter here."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "calib"))
    import keyboard as KB
    z = np.where([k in KB.BLACK for k in range(88)], KB.ZB, KB.ZW)
    return np.stack([np.zeros(88), KB.Y, z], 1)


def _clock_score(tips, K, on, key, t0, fps):
    n = len(tips); i = np.round((on - t0) * fps).astype(int); ok = (i >= 0) & (i < n)
    if ok.sum() < 0.5 * len(on):
        return np.inf
    d = np.linalg.norm(tips[i[ok]] - K[key[ok]][:, None, 1:], axis=-1)       # (samples, 10)
    d = np.nanmin(np.where(np.isfinite(d), d, np.inf), 1); d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else np.inf


def midi_clock(X, fps, notes, search=(-3.0, 3.0), rate=0.02):
    """Video frame 0 on the MIDI clock (t0) and the frame rate on the MIDI clock.  X (n, 2, 21, 3) triangulated hands
    (piano frame); notes from pretty_midi; fps: first guess.  The MIDI and video clocks of the older sessions differ in
    rate by up to ~1 %, so the rate is searched (+-rate) together with t0.
    Score = median over sounding notes of the distance (y, z) from the key to the nearest fingertip."""
    K = key_points(); n = len(X)
    tips = X[:, :, TIPS][..., 1:].reshape(n, 10, 2)                       # (n, 10, [y, z])
    ns = [nt for nt in notes if 21 <= nt.pitch <= 108 and nt.end - nt.start > 0.06]
    # sample each note at 1/4, 1/2 and 3/4 of its (first 0.4 s): the finger is on the key while it sounds
    on = np.array([nt.start + f * min(nt.end - nt.start, 0.4) for nt in ns for f in (0.25, 0.5, 0.75)])
    key = np.array([nt.pitch - 21 for nt in ns for f in (0.25, 0.5, 0.75)])
    grid = np.arange(search[0], search[1] + 1e-9, 1.0 / fps)
    at_guess = min(_clock_score(tips, K, on, key, t0, fps) for t0 in grid)
    best = (np.inf, 0.0, fps)
    # coarse: rate in 0.2 % steps x t0 in 1-frame steps; fine: 0.05 % x half frames around the best
    for f in fps * (1 + np.arange(-rate, rate + 1e-9, 0.002)):
        for t0 in grid:
            sc = _clock_score(tips, K, on, key, t0, f)
            if sc < best[0]:
                best = (sc, float(t0), float(f))
    _, t0c, fc = best
    for f in fc * (1 + np.arange(-0.002, 0.002 + 1e-9, 0.0005)):
        for t0 in np.arange(t0c - 2.0 / fps, t0c + 2.0 / fps + 1e-9, 0.5 / fps):
            sc = _clock_score(tips, K, on, key, t0, f)
            if sc < best[0]:
                best = (sc, float(t0), float(f))
    return best[1] + LAG, best[2], dict(tip_key_mm=best[0] * 1000, tip_key_mm_fps_guess=at_guess * 1000, fps_guess=fps)


def estimate(calib, kps, cams, take_dir, notes):
    """Everything run_take needs in place of meta.json: (t0 on the MIDI clock, fps, camera offsets, diagnostics)."""
    offsets, odiag = camera_offsets(calib, kps, cams)
    n = len(kps[cams[0]]["kp"]); fps = fps_from_wav(take_dir, n)
    tri = T.run(calib, kps, offsets, fps=fps)
    t0, fps, mdiag = midi_clock(tri["X"], fps, notes)
    return t0, fps, offsets, dict(camera_offset_errors=odiag, wav_s=wav_seconds(take_dir), **mdiag), tri
