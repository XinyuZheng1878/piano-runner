import json
from pathlib import Path

import numpy as np

from fb import handdist

TAKE = Path(__file__).resolve().parents[3] / "work/hd_shadow/shadow_202612020135.npz"


def _dirs(tmp_path):
    z = np.load(TAKE); base = z["obs"].astype(np.float32); hum = []
    for s in range(3):
        d = tmp_path / f"2026120{s + 1}"; d.mkdir(); hum.append(d)
        for i in range(2):
            o = base + np.random.default_rng(10 * s + i).normal(0, .01, base.shape).astype(np.float32)
            np.savez(d / f"t{i}.npz", obs=o, ep=z["ep"], ach=z["ach"])
    ex = tmp_path / "e"; ex.mkdir(); o = base.copy(); o[:, 2:24] += .5; o[:, 28:50] -= .4      # robot-like: other shape
    np.savez(ex / "sac.npz", obs=o, ep=z["ep"], ach=z["ach"])
    return hum, ex, z


def test_check_and_score(tmp_path):
    hum, ex, z = _dirs(tmp_path)
    r = handdist.check(hum, [ex], tmp_path / "check.json", tmp_path / "ref.npz")
    assert r["passed"] and r["clean_median"] < r["sac_median"]
    ref = handdist.load_reference(tmp_path / "ref.npz")
    base = z["obs"][:200].astype(np.float32); far = base.copy(); far[:, 2:24] += .5
    ach = np.zeros((200, 88), bool); want = ach.copy()
    for name, o in (("a", base), ("b", far)):
        np.savez(tmp_path / name / "eval_5000000.npz" if (tmp_path / name).mkdir() is None else None,
                 obs_0=o.astype(np.float16), ach_0=ach, want_0=want, files=np.array(["p"]), n_seen=np.array(0))
    res = handdist.score(tmp_path / "ref.npz", {"a": [tmp_path / "a/eval_5000000.npz"], "b": [tmp_path / "b/eval_5000000.npz"]},
                         tmp_path / "s.json")
    assert res["a"][5000000]["human_dist"] < res["b"][5000000]["human_dist"]
    assert res["paired"][5000000]["human_dist"]["diff"] < 0 and json.loads((tmp_path / "s.json").read_text())


def test_score_experts(tmp_path):
    hum, ex, z = _dirs(tmp_path)
    handdist.check(hum, [ex], tmp_path / "c.json", tmp_path / "ref.npz")
    r = handdist.score_experts(tmp_path / "ref.npz", {"sac": [ex], "human": [hum[0]]}, tmp_path / "e.json")
    assert r["sac"]["all_median"] > r["human"]["all_median"] and r["sac"]["n_episodes"] >= 1
