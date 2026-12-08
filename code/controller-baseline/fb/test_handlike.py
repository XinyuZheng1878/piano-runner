import json
from pathlib import Path

import numpy as np

from fb import handlike


ROOT = Path(__file__).resolve().parents[3]
TAKE = ROOT / "work/hd_shadow/shadow_202612020135.npz"


class CheapFK:
    """Keeps the CV/serialization test quick; the invariance test uses the actual HandFK separately."""
    def features(self, obs):
        import torch
        o = np.asarray(obs)
        # Same hand-only inputs selected by HandFK; enough dimensions to exercise the full window pipeline.
        return torch.tensor(np.concatenate([o[:, 2:24], o[:, 28:50], o[:, 54:76], o[:, 80:102]], 1), dtype=torch.float32)

    @staticmethod
    def names(): return [f"f{i}" for i in range(88)]


def _synthetic(tmp_path):
    z = np.load(TAKE); base = z["obs"]
    dirs = []
    for g in range(3):
        d = tmp_path / f"2026120{g + 1}"; d.mkdir(); dirs.append(d)
        lines = ["file\tposture\tposture_kind\tper_note_f1_physical"]
        for label in (0, 1):
            o = base.copy(); rng = np.random.default_rng(100 * g + label)
            o += rng.normal(0, .002, o.shape).astype(np.float32)
            if label:
                o[:, [2, 28]] += .6
            name = f"PLAYER_{g:02d}__{'wrong' if label else 'good'}.npz"
            np.savez(d / name, ep=z["ep"], obs=o, ach=z["ach"])
            lines.append(f"{name}\t\t{'错误' if label else '正确'}\t")
        (d / "posture.tsv").write_text("\n".join(lines), encoding="utf-8")
    return dirs, base


def test_cv_gate_and_model_roundtrip(tmp_path, monkeypatch):
    dirs, _ = _synthetic(tmp_path)
    monkeypatch.setattr(handlike.HandFK, "from_env", lambda: CheapFK())
    out = tmp_path / "model.npz"; report = handlike.train(dirs, out, win=20, stride=10)
    assert report["pooled_oog_take_auc"] > .9 and report["gate"]
    model = handlike.load_model(out); x, _ = handlike.take_windows(handlike.load_human(dirs), CheapFK(), 20, 10)
    assert np.array_equal(handlike.probabilities(model, x), handlike.probabilities(handlike.load_model(out), x))


def test_handfk_ignores_wrist_and_forearm():
    from fb.hand_fk import HandFK
    z = np.load(TAKE); o = z["obs"][:32].copy(); changed = o.copy()
    changed[:, [0, 1, 24, 25, 26, 27, 50, 51, 52, 53, 76, 77, 78, 79, 102, 103]] += .7
    fk = HandFK.from_env()
    np.testing.assert_allclose(fk.features(o).numpy(), fk.features(changed).numpy(), atol=1e-6)


def test_score_and_key_metrics(tmp_path, monkeypatch):
    dirs, base = _synthetic(tmp_path); monkeypatch.setattr(handlike.HandFK, "from_env", lambda: CheapFK())
    model_path = tmp_path / "model.npz"; handlike.train(dirs, model_path)
    ach = np.zeros((4, 88), bool); want = np.zeros_like(ach); ach[:, [3, 5]] = True; want[:, 4] = True
    # key 3 and 5 are both adjacent to target 4, so both rates are 1.
    assert handlike.motion_metrics(base[:4], ach, want)[:2] == (1.0, 1.0)
    r = tmp_path / "eval.npz"; np.savez(r, obs_0=base[:80].astype(np.float16), ach_0=ach.repeat(20, 0), want_0=want.repeat(20, 0), files=np.array(["piece"]), n_seen=np.array(0))
    result = handlike.score(model_path, [r], tmp_path / "score.json")
    assert np.isfinite(result["clips"][0]["hand_likeness"]) and result["unseen"]["wrong_rate"] == 1.0
    assert json.loads((tmp_path / "score.json").read_text())["unseen"]["n_clips"] == 1
