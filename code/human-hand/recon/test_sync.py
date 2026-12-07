"""Timing estimated without meta.json must match the recorded timing on 20261202 takes (which have meta.json).

Skipped when the takes fetched by hd40_diag_fetch are not present.
"""
import json
from pathlib import Path
import numpy as np
import pretty_midi
import pytest

import replay as R
import sync as S
import triangulate as T

ROOT = Path(__file__).resolve().parents[3]
TAKES = ROOT / "piano-runner" / "results" / "hd40_diag_fetch"
CALIB = Path(__file__).resolve().parents[1] / "calib" / "sessions" / "20261202.json"
CAMS = ["CAM_1", "CAM_3", "CAM_5"]
GOOD = ["哈农_No.1_TIME_36S_BPM_100_TAKE_02", "巴赫BWV847赋格_TIME_26S_TAKE_03", "莫扎特K330_TIME_1M1S_TAKE_03", "车尔尼599_TIME_33S_TAKE_15"]


@pytest.mark.skipif(not TAKES.exists(), reason="hd40 takes not fetched")
@pytest.mark.parametrize("take", GOOD)
def test_estimated_timing_matches_meta(take):
    d = TAKES / take; meta = json.load(open(d / "meta.json")); calib = json.load(open(CALIB))
    clocks = {c: R.frame_clock(meta, c) for c in CAMS}; t_ref, fps = clocks[CAMS[0]]
    true = {c: int(round((t_ref - clocks[c][0]) * fps)) for c in CAMS}
    kps = {c: dict(np.load(d / f"{c}.npz")) for c in CAMS}
    off, _ = S.camera_offsets(calib, kps, CAMS)
    assert all(abs(off[c] - true[c]) <= 1 for c in CAMS), (off, true)
    notes = [n for i in pretty_midi.PrettyMIDI(str(d / "midi_C2MIDI_Pro.mid")).instruments for n in i.notes]
    t0, f, diag = S.midi_clock(T.run(calib, kps, off, fps=fps * 1.008)["X"], fps * 1.008, notes)   # start from a wrong rate
    assert abs(t0 - t_ref) < 0.06, (t0, t_ref, diag)     # within 2 frames
    n = len(kps[CAMS[0]]["kp"])
    end_err = (t0 + n / f) - (t_ref + n / fps)          # the rate is recovered: the last frame lands within 3 frames
    assert abs(end_err) < 0.1, (end_err, f, fps)
