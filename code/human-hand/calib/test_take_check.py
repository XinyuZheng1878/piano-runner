import take_check


def test_override_keeps_good_fit_drops_bad():
    cam = {"rvec": [0, 0, 0], "tvec": [0, 0, 1], "f": 582.0, "seeds": [[1, 2]]}
    good = take_check.override({"rvec": [1, 1, 1], "tvec": [0, 0, 2], "dark_ok": 0.99, "bright_ok": 0.9}, cam)
    assert good["rvec"] == [1, 1, 1] and good["f"] == 582.0 and good["seeds"] == [[1, 2]]
    assert take_check.override({"rvec": [1, 1, 1], "tvec": [0, 0, 2], "dark_ok": 0.9, "bright_ok": 0.99}, cam) is None
