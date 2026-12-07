"""Fake-tree acceptance tests for the automatic conversion driver."""
import csv
import fcntl
import json
import os
import time

import driver
from scan import scan

CAMS = ("CAM_1", "CAM_3", "CAM_5")


def take(root, session, rel="song", cams=CAMS, meta=False, age=3600):
    path = root / session / rel; path.mkdir(parents=True, exist_ok=True)
    (path / "song.mid").write_text("")
    if meta: (path / "meta.json").write_text("{}")
    for cam in cams: (path / (cam + ".avi")).write_text("")
    then = time.time() - age
    for item in path.iterdir(): os.utime(item, (then, then))
    return path


def calibration(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cams": {cam: {} for cam in CAMS}}))


def good_calibration(path):
    path.write_text(json.dumps({"cams": {cam: {"dark_ok": .96, "bright_ok": .86} for cam in CAMS},
                                "per_take": {cam: {"start": {"corner_shift_px": 2}} for cam in CAMS}}))


def paths(tmp_path):
    return tuple(str(tmp_path / x) for x in ("D", "K", "S", "SH", "C", "R"))


def fake_batch(monkeypatch):
    class Batch:
        COLUMNS = ["take id", "status", "physical_f1"]
        @staticmethod
        def _row(x): return {key: x.get(key, "") for key in Batch.COLUMNS}
    monkeypatch.setattr(driver, "_batch_module", lambda: Batch)


def test_scan_stability(tmp_path):
    d, k, s, _, c, _ = paths(tmp_path); take(tmp_path / "D", "20261105", age=60)
    assert scan(d, k, s, c)[0]["next"] == "wait"
    row = scan(d, k, s, c, now=time.time() + 2000)[0]
    assert row["stable"] and row["next"] == "kp"


def test_missing_camera_and_non_date_folder(tmp_path):
    d, k, s, _, c, _ = paths(tmp_path); take(tmp_path / "D", "20261105", cams=("CAM_1", "CAM_5"))
    (tmp_path / "D" / "scratch").mkdir()
    row = scan(d, k, s, c)[0]
    assert not row["stable"] and row["session"] == "20261105"


def test_stale_kp_is_missing(tmp_path):
    d, k, s, _, c, _ = paths(tmp_path); path = take(tmp_path / "D", "20261105")
    out = tmp_path / "K" / "20261105" / "song" / "CAM_3.npz"; out.parent.mkdir(parents=True); out.write_text("")
    os.utime(out, (os.path.getmtime(path / "CAM_3.avi") - 1, ) * 2)
    row = scan(d, k, s, c)[0]
    assert "20261105/song/CAM_3.avi" in row["kp_missing"] and row["next"] == "kp"


def test_ref_calibration_prefers_earlier_same_format(tmp_path):
    d, k, s, _, c, _ = paths(tmp_path); root = tmp_path / "D"; calib = tmp_path / "C"
    take(root, "20261101"); take(root, "20261103", meta=True); take(root, "20261105")
    take(root, "20261106", meta=True); take(root, "20261109", meta=True)
    calibration(calib / "20261101.json"); calibration(calib / "20261103.json"); calibration(calib / "20261109.json")
    rows = {r["session"]: r for r in scan(d, k, s, c)}
    assert rows["20261105"]["ref_calib"].endswith("20261101.json")
    assert rows["20261106"]["ref_calib"].endswith("20261103.json")


def test_full_cycle_parallel_and_idempotent(tmp_path, monkeypatch):
    fake_batch(monkeypatch); d, k, s, sh, c, r = paths(tmp_path); root = tmp_path / "D"
    take(root, "20261101"); calibration(tmp_path / "C" / "20261101.json"); take(root, "20261105", "player/song")
    calls, batches = [], []
    def one(cmd, cwd, env):
        calls.append((cmd, env.get("CUDA_VISIBLE_DEVICES"))); script = os.path.basename(cmd[1])
        if script == "kp_batch.py":
            out = tmp_path / "K" / "20261105" / "player" / "song"; out.mkdir(parents=True, exist_ok=True)
            for cam in CAMS: (out / (cam + ".npz")).write_text("")
        elif script == "session_calib.py": good_calibration(tmp_path / "R" / "20261105.calib.json")
        elif script == "batch.py":
            out = tmp_path / "S" / "20261105" / "player" / "song"; out.mkdir(parents=True)
            for name in ("sim_data.npz", "shadow.npz"): (out / name).write_text("")
            (out / "summary.json").write_text(json.dumps({"status": "ok", "physical_f1": 1}))
        elif script == "session_readme.py":
            out = tmp_path / "S" / "20261105"; out.mkdir(parents=True, exist_ok=True); (out / "README.md").write_text("ok")
        return 0
    def many(jobs): batches.append(jobs); return [one(*job) for job in jobs]
    result = driver.cycle(d, k, s, sh, c, report=r, gpus=("3", "4"), sessions=["20261105"], runner=one, many_runner=many)
    assert [x["step"] for x in result["actions"]] == ["kp", "kp", "calib", "take_check", "convert", "report"]
    assert len(batches) == 1 and [j[2]["CUDA_VISIBLE_DEVICES"] for j in batches[0]] == ["3", "4"]
    assert (tmp_path / "SH" / "20261105" / "player__song.npz").exists()
    assert not driver.cycle(d, k, s, sh, c, report=r, gpus=("3", "4"), sessions=["20261105"], runner=one, many_runner=many)["actions"]


def test_calibration_gate_failure_is_not_copied(tmp_path):
    d, k, s, sh, c, r = paths(tmp_path); root = tmp_path / "D"; take(root, "20261101"); calibration(tmp_path / "C" / "20261101.json"); take(root, "20261105")
    for cam in CAMS:
        p = tmp_path / "K" / "20261105" / "song" / (cam + ".npz"); p.parent.mkdir(parents=True, exist_ok=True); p.write_text("")
    commands = []
    def one(cmd, cwd, env):
        commands.append(cmd)
        if os.path.basename(cmd[1]) == "session_calib.py":
            (tmp_path / "R").mkdir(exist_ok=True)
            (tmp_path / "R" / "20261105.calib.json").write_text(json.dumps({"cams": {cam: {"dark_ok": .8, "bright_ok": 1} for cam in CAMS}, "per_take": {cam: {"start": {"corner_shift_px": 1}} for cam in CAMS}}))
        return 0
    result = driver.cycle(d, k, s, sh, c, report=r, sessions=["20261105"], runner=one)
    assert any("calib gate failed" in x for x in result["alerts"])
    assert not (tmp_path / "C" / "20261105.json").exists() and not any(os.path.basename(x[1]) == "batch.py" for x in commands)


def test_rebuild_csv_uses_real_summaries(tmp_path, monkeypatch):
    fake_batch(monkeypatch); out = tmp_path / "S" / "20261105" / "song"; out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps({"take id": "20261105/song", "status": "ok", "physical_f1": .91}))
    (tmp_path / "S" / "20261105_summary.csv").write_text("take id,status\n20261105/song,skipped\n")
    driver.rebuild_csv(str(tmp_path / "S"), "20261105")
    row = list(csv.DictReader(open(tmp_path / "S" / "20261105_summary.csv")))[0]
    assert row["status"] == "ok" and row["physical_f1"] == "0.91"


def test_shadow_mirror_naming(tmp_path):
    for rel in ("player/song", "有误/player/bad"):
        p = tmp_path / "S" / "20261105" / rel; p.mkdir(parents=True); (p / "shadow.npz").write_text(rel)
    driver._mirror(str(tmp_path / "S"), str(tmp_path / "SH"), "20261105")
    assert (tmp_path / "SH" / "20261105" / "player__song.npz").exists()
    assert (tmp_path / "SH" / "20261105_有误" / "player__bad.npz").exists()


def test_lock_busy(tmp_path, capsys):
    d, k, s, sh, c, r = paths(tmp_path); os.makedirs(r)
    lock = open(tmp_path / "R" / "driver.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert driver.cycle(d, k, s, sh, c, report=r)["busy"] and capsys.readouterr().out.strip() == "busy"
    fcntl.flock(lock, fcntl.LOCK_UN); lock.close()


def test_incomplete_step_does_not_loop(tmp_path):
    d, k, s, sh, c, r = paths(tmp_path); take(tmp_path / "D", "20261105")
    calls = []
    def one(cmd, cwd, env): calls.append(cmd); return 0
    result = driver.cycle(d, k, s, sh, c, report=r, sessions=["20261105"], runner=one)
    assert len(calls) == 1 and any("kp still incomplete after running (3 items)" in x for x in result["alerts"])


def test_failed_take_is_not_retried_and_failed_gate_not_rerun(tmp_path, monkeypatch):
    fake_batch(monkeypatch); d, k, s, sh, c, r = paths(tmp_path); root = tmp_path / "D"
    take(root, "20261101"); calibration(tmp_path / "C" / "20261101.json"); take(root, "20261105", "song")
    out = tmp_path / "K" / "20261105" / "song"; out.mkdir(parents=True)
    for cam in CAMS: (out / (cam + ".npz")).write_text("")
    calls = []
    def one(cmd, cwd, env):
        calls.append(os.path.basename(cmd[1]))
        if calls[-1] == "session_calib.py":
            (tmp_path / "R").mkdir(exist_ok=True)
            (tmp_path / "R" / "20261105.calib.json").write_text(json.dumps({"cams": {"CAM_1": {"dark_ok": 0.5, "bright_ok": 0.5}}, "per_take": {}}))
        return 0
    driver.cycle(d, k, s, sh, c, report=r, sessions=["20261105"], runner=one, many_runner=lambda j: [0] * len(j))
    driver.cycle(d, k, s, sh, c, report=r, sessions=["20261105"], runner=one, many_runner=lambda j: [0] * len(j))
    assert calls == ["session_calib.py"]                       # second cycle does not recalibrate the same files
    # a failed take counts as tried
    calibration(tmp_path / "C" / "20261105.json")
    o = tmp_path / "S" / "20261105" / "song"; o.mkdir(parents=True); (o / "summary.json").write_text(json.dumps({"status": "failed"}))
    row = [x for x in scan(d, k, s, c, min_age_s=0) if x["session"] == "20261105"][0]
    assert row["sim_missing"] == [] and row["next"] in ("report", "done")
