import csv
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pretty_midi

sys.path.insert(0, os.path.dirname(__file__))
import batch


def _take(root, name):
    d = root / "20261202" / name
    d.mkdir(parents=True)
    meta = {"timing": {"record_start_perf_ns": 0}, "modalities": {"cameras": {}}}
    for cam in ("CAM_1", "CAM_3", "CAM_5"):
        meta["modalities"]["cameras"][cam] = {"frames_written": 4, "first_perf_ns": 0, "last_perf_ns": 100000000}
    (d / "meta.json").write_text(json.dumps(meta))
    midi = pretty_midi.PrettyMIDI(); inst = pretty_midi.Instrument(0)
    inst.notes.append(pretty_midi.Note(90, 60, 0, .05)); midi.instruments.append(inst); midi.write(str(d / "take.mid"))
    return d


def _projected_kp(kp_root, take_id):
    """Write kp_batch-shaped arrays made by projecting a small synthetic 3-D hand."""
    calib = json.loads((Path(__file__).parent.parent / "calib" / "sessions" / "20261202.json").read_text())
    X = np.zeros((21, 3), np.float32)
    X[:, 0] = -.03; X[:, 1] = np.linspace(-.08, .08, 21); X[:, 2] = .08
    out = kp_root / take_id; out.mkdir(parents=True)
    for name, c in calib["cams"].items():
        uv, _ = cv2.projectPoints(X, np.array(c["rvec"]), np.array(c["tvec"]),
                                  np.array([[c["f"], 0, c["cx"]], [0, c["f"], c["cy"]], [0, 0, 1.]]), None)
        kp = np.zeros((4, 133, 2), np.float32); score = np.zeros((4, 133), np.float32)
        kp[:, 91:112] = uv.reshape(1, 21, 2); kp[:, 112:133] = uv.reshape(1, 21, 2)
        score[:, 91:133] = 1
        np.savez_compressed(out / (name + ".npz"), kp=kp, score=score)


def test_batch_discovers_skips_and_only_missing(tmp_path, monkeypatch):
    data, kp, out = tmp_path / "data", tmp_path / "kp", tmp_path / "out"
    complete = _take(data, "nested/complete")
    _take(data, "missing_kp")
    _projected_kp(kp, "20261202/nested/complete")
    calls = tmp_path / "calls.txt"     # workers are forked processes: count calls through a file

    def fake_run(calib_path, take_dir, kp_dir, out_dir, cams=None, render=False):
        with open(calls, "a") as f:
            f.write(take_dir + "\n")
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "tri.npz"), X=np.zeros((2, 2, 21, 3)))
        return {"frames": 2, "ok_left": 1., "ok_right": 1., "reproj_px_median": 1., "ik_err_mm_median": 2.,
                "move_mm_median": 3., "heldout_abs_dy_mm": 4., "heldout_abs_dz_mm": 5., "kinematic_f1": .6, "physical_f1": .5}

    def convert(*args, **kwargs):
        return {"ep": np.array([0, 0]), "q": np.zeros((2, 1)), "ach": np.zeros((2, 88), np.uint8), "obs": np.zeros((2, 223))}, object()

    monkeypatch.setattr(batch.run_take, "run", fake_run)
    monkeypatch.setattr(batch, "export_sim_data", lambda out_dir, take_dir, cam: open(os.path.join(out_dir, "sim_data.npz"), "w").close())
    monkeypatch.setattr(batch, "to_shadow", SimpleNamespace(convert=convert, check=lambda out, ctx: {"fingertip_on_key_frac": .75}))
    got = batch.run_batch(str(data), str(kp), str(out), "20261202", workers=1)
    assert [(r["take id"], r["status"]) for r in got] == [("20261202/missing_kp", "skipped"), ("20261202/nested/complete", "ok")]
    with open(out / "20261202_summary.csv") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == batch.COLUMNS
    assert rows[1]["shadow rows"] == "2"
    batch.run_batch(str(data), str(kp), str(out), "20261202", workers=1, only_missing=True)
    assert len(calls.read_text().splitlines()) == 1
