"""Per-take camera overrides (<session>.takes.json from calib/take_check.py) reach the take's job."""
import json, sys, types
sys.modules.setdefault("run_take", types.ModuleType("run_take"))      # the job itself is not run here
import batch


def _tree(tmp_path):
    data, kp, cal = tmp_path / "D", tmp_path / "K", tmp_path / "C"
    for t in ("a", "b", "c"):
        (data / "S" / t).mkdir(parents=True); (data / "S" / t / "x.mid").write_text("")
        (kp / "S" / t).mkdir(parents=True)
        for c in ("CAM_1", "CAM_3", "CAM_5"):
            (kp / "S" / t / f"{c}.npz").write_text("")
    cal.mkdir()
    cams = {c: {"rvec": [0, 0, 0], "tvec": [0, 0, 1], "f": 582.0} for c in ("CAM_1", "CAM_3", "CAM_5")}
    json.dump({"cams": cams}, open(cal / "S.json", "w"))
    json.dump({"takes": {"S/a": {"CAM_1": {"rvec": [9, 9, 9], "tvec": [0, 0, 1], "f": 582.0}},
                         "S/b": {"CAM_3": None},
                         "S/c": {"CAM_1": None, "CAM_3": None}}}, open(cal / "S.takes.json", "w"))
    return data, kp, cal


def test_overrides(tmp_path, monkeypatch):
    data, kp, cal = _tree(tmp_path); seen = {}
    monkeypatch.setattr(batch.mp, "get_context", lambda *_: types.SimpleNamespace(Pool=None))
    class P:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def imap_unordered(self, f, jobs):
            for j in jobs:
                seen[j[0]] = j
                yield {"take id": j[0], "status": "ok"}
    monkeypatch.setattr(batch.mp, "get_context", lambda *_: types.SimpleNamespace(Pool=P))
    batch.run_batch(str(data), str(kp), str(tmp_path / "S_out"), "S", workers=1, calib_dir=str(cal))
    a, b = seen["S/a"], seen["S/b"]
    assert json.load(open(a[4]))["cams"]["CAM_1"]["rvec"] == [9, 9, 9] and a[5] == ["CAM_1", "CAM_3", "CAM_5"]
    assert json.load(open(a[4]))["cams"]["CAM_3"]["rvec"] == [0, 0, 0]
    assert b[5] == ["CAM_1", "CAM_5"]
    c = seen["S/c"]                                       # dropping two of three cameras: keep the session calibration
    assert c[5] == ["CAM_1", "CAM_3", "CAM_5"] and json.load(open(c[4]))["cams"]["CAM_1"]["rvec"] == [0, 0, 0]
