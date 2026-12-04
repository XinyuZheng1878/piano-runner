"""The hand IK must not stay in a wrong pose (fit_hand: restart, refinger, pressing weight, anatomical ranges), and
the low-scoring takes of the first 20261202 batch replay their notes."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fit_hand as F, scene, mujoco


ROOT = Path(__file__).resolve().parents[3]
TAKES = ROOT / "piano-runner" / "results" / "hd40_diag_fetch"


@pytest.mark.skipif(not TAKES.exists(), reason="diagnostic takes (hd40_diag_fetch) are not mounted")
def test_playing_fingertips_reach_their_keys():
    """车尔尼599 58S take, first 200 frames: the fingertips that play a note are fitted onto it (before the fixes the
    left thumb stayed ~30 mm off for whole passages)."""
    import midi_guide as MG, replay as R
    take = TAKES / "车尔尼599_TIME_58S_TAKE_02"; d = np.load(take / "tri.npz"); rep = json.load(open(take / "replay.json"))
    times = rep["t0"] + np.arange(len(d["X"])) / rep["fps"] + rep["best_offset_s"]
    X, _, P = MG.refine(d["X_offset"], R.midi_roll(glob.glob(str(take / "*.mid"))[0], times), with_pressing=True)
    f = F.fit(X[:200], pressing=P[:200]); e = f["err"][:, :, F.TIPS][P[:200]]
    assert np.nanpercentile(e, 90) < 0.008, np.nanpercentile(e, 90) * 1000


# per-note F1 of the physics replay reached with restart + refinger + pressing weight + pressing fingers kept in
# depenetrate (before those: 0.35, 0.39, 0.72, 0.52)
FLOOR = {"车尔尼599_TIME_33S_TAKE_15": 0.90, "巴赫BWV847赋格_TIME_26S_TAKE_03": 0.92, "莫扎特K330_TIME_1M1S_TAKE_03": 0.91,
         "车尔尼599_TIME_58S_TAKE_02": 0.78}


@pytest.mark.skipif(not TAKES.exists(), reason="diagnostic takes (hd40_diag_fetch) are not mounted")
@pytest.mark.parametrize("take", sorted(FLOOR))
def test_hard_takes_replay_their_notes(take, tmp_path):
    import run_take
    calib = Path(__file__).resolve().parents[1] / "calib" / "sessions" / "20261202.json"
    s = run_take.run(str(calib), str(TAKES / take), str(TAKES / take), str(tmp_path))
    assert s["per_note_f1_physical"] >= FLOOR[take], s
    assert s["ik_err_mm_median"] <= 7.0, s


def test_hand_without_wrist_and_knuckles_does_not_crash():
    """A hand seen only by its fingers (wrist and knuckles missing) on its first frame must still be fitted."""
    import fit_hand as F
    rng = np.random.default_rng(1)
    X = np.full((3, 2, 21, 3), np.nan)
    base = np.array([0.0, 0.25, 0.10])
    for h, dx in ((0, -0.15), (1, 0.15)):
        pts = base + [dx, 0, 0] + rng.normal(0, 0.03, (21, 3))
        X[:, h] = pts
    X[0, :, [0, 1, 5, 9, 13, 17]] = np.nan          # first frame: no wrist / knuckles
    r = F.fit(X)
    assert np.isfinite(r["qpos"]).all()
