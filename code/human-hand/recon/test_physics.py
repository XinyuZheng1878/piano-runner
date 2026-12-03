"""Regression test for the measured HD07 pilot replay.

It is intentionally skipped when the read-only pilot inputs are not mounted,
so the ordinary synthetic test suite remains portable.
"""
import json
from pathlib import Path
import numpy as np
import pytest

from replay import Sim, frame_clock, midi_roll
import note_eval


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "work" / "hd_pilot" / "fit.npz"
TAKE = ROOT / "piano-runner" / "results" / "hd07_takefiles" / "files"


@pytest.mark.skipif(not (PILOT.exists() and (TAKE / "meta.json").exists()), reason="HD07 pilot inputs are not mounted")
def test_hd07_physics_replay_matches_midi():
    fit = np.load(PILOT); meta = json.load(open(TAKE / "meta.json"))
    t0, fps = frame_clock(meta, "CAM_1")
    times = t0 + np.arange(len(fit["qpos"])) / fps
    midi = TAKE / "midi_C2MIDI_Pro.mid"
    sim = Sim(fit["rest_rh"], fit["rest_lh"])
    _, _, diag = sim.physical(fit["qpos"], fps, diagnostics=True)
    score = note_eval.evaluate(diag["key_depression"], str(midi), times)
    assert score["f1"] >= .95, score
    assert diag["tip_error_median_mm"] <= 3., diag
