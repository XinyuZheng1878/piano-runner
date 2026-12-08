"""Train and apply a posture-only, held-out-subject hand-likeness measure."""
import argparse
import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from fb.hand_fk import HandFK


def _paths(value):
    return [Path(x) for x in value.split(",") if x]


def _postures(directory):
    """Return basename -> label.  Unlisted recordings deliberately remain normal."""
    p = directory / "posture.tsv"
    if not p.exists():
        return {}
    with p.open(newline="", encoding="utf-8-sig") as f:
        return {Path(r.get("file", "")).name: int(r.get("posture_kind") == "错误")
                for r in csv.DictReader(f, delimiter="\t")}


def group_for(path):
    m = re.match(r"(PLAYER_\d+)__", path.name)
    return m.group(1) if m else re.sub(r"_有误$", "", path.parent.name)


def load_human(dirs):
    """Load human takes, retaining their source and take-level label/group metadata."""
    rows = []
    for d in dirs:
        labels = _postures(d)
        for p in sorted(d.glob("*.npz")):
            try:
                z = np.load(p)
                if not {"obs", "ep", "ach"}.issubset(z.files):
                    continue
                rows.append(dict(path=p, obs=np.asarray(z["obs"], np.float32), ep=np.asarray(z["ep"]),
                                 ach=np.asarray(z["ach"]), label=labels.get(p.name, 0), group=group_for(p),
                                 session=re.sub(r"_有误$", "", d.name)))
            except (OSError, ValueError, KeyError) as e:
                warnings.warn(f"skipping {p}: {e}")
    return rows


def _windows(features, ep, win, stride):
    out = []
    for e in np.unique(ep):
        x = features[ep == e]
        if len(x) < win:
            continue
        for i in range(0, len(x) - win + 1, stride):
            q = x[i:i + win]
            out.append(np.concatenate([q.mean(0), q.std(0)]))
    return np.asarray(out, dtype=np.float32)


def take_windows(takes, fk, win, stride):
    """Return window rows and their take index; this is also the testable feature boundary."""
    xs, owners = [], []
    for i, t in enumerate(takes):
        feat = fk.features(t["obs"][:, :104]).detach().cpu().numpy()
        x = _windows(feat, t["ep"], win, stride)
        if len(x):
            xs.append(x); owners.append(np.full(len(x), i, int))
    if not xs:
        raise ValueError("no complete windows; reduce --win or provide longer episodes")
    return np.concatenate(xs), np.concatenate(owners)


def _fit(x, y, C):
    # sklearn's Newton solver is substantially less robust for near-constant float32 columns.
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(0); std = x.std(0); std[std < 1e-8] = 1.0
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=0, solver="liblinear")
    clf.fit((x - mean) / std, y)
    return mean, std, clf


def probabilities(model, x):
    x = np.asarray(x, dtype=np.float64)
    z = np.nan_to_num((x - model["mean"]) / model["std"], nan=0.0, posinf=10.0, neginf=-10.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        logits = z @ model["coef"] + model["intercept"]
    logits = np.nan_to_num(logits, nan=0.0, posinf=80.0, neginf=-80.0)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def _take_auc(prob, owners, takes):
    ids = np.unique(owners)
    y = np.array([takes[i]["label"] for i in ids])
    p = np.array([prob[owners == i].mean() for i in ids])
    return (float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None, ids, y, p)


def cross_validate(x, owners, takes, C):
    present = set(np.unique(owners).tolist())
    groups = sorted({t["group"] for i, t in enumerate(takes) if i in present})
    report, pooled_y, pooled_p = [], [], []
    for g in groups:
        test_ids = np.array([i for i, t in enumerate(takes) if t["group"] == g and np.any(owners == i)])
        train_ids = np.array([i for i, t in enumerate(takes) if t["group"] != g and np.any(owners == i)])
        ty = np.array([takes[i]["label"] for i in test_ids])
        ry = np.array([takes[i]["label"] for i in train_ids])
        if len(np.unique(ty)) < 2 or len(np.unique(ry)) < 2:
            continue
        tr = np.isin(owners, train_ids); te = np.isin(owners, test_ids)
        mean, std, clf = _fit(x[tr], np.array([takes[i]["label"] for i in owners[tr]]), C)
        p = probabilities(dict(mean=mean, std=std, coef=clf.coef_[0], intercept=clf.intercept_[0]), x[te])
        wa = float(roc_auc_score(np.array([takes[i]["label"] for i in owners[te]]), p))
        ta, ids, y, pp = _take_auc(p, owners[te], takes)
        report.append({"group": g, "take_auc": ta, "window_auc": wa,
                       "n_label_0": int((ty == 0).sum()), "n_label_1": int((ty == 1).sum())})
        pooled_y.extend(y.tolist()); pooled_p.extend(pp.tolist())
    pooled = float(roc_auc_score(pooled_y, pooled_p)) if len(set(pooled_y)) == 2 else None
    gate = bool(pooled is not None and pooled >= .75 and report and all(r["take_auc"] >= .6 for r in report))
    return {"groups": report, "pooled_oog_take_auc": pooled, "gate": gate}


def leakage_auc(x, owners, takes, C):
    candidates = []
    for s in sorted({t["session"] for t in takes}):
        ids = [i for i, t in enumerate(takes) if t["session"] == s and t["label"] == 0 and np.any(owners == i)]
        if len(ids) >= 20:
            candidates.append((s, ids))
    if len(candidates) < 2:
        return None
    (a, ia), (b, ib) = candidates[:2]
    mask = np.isin(owners, ia + ib); y = np.isin(owners[mask], ib).astype(int)
    mean, std, clf = _fit(x[mask], y, C)
    return {"sessions": [a, b], "auc": float(roc_auc_score(y, probabilities(dict(mean=mean, std=std, coef=clf.coef_[0], intercept=clf.intercept_[0]), x[mask])))}


def train(dirs, out, win=20, stride=10, C=1.0, report_path=None):
    takes = load_human(dirs)
    if not takes or len({t["label"] for t in takes}) != 2:
        raise ValueError("need both correct/normal (0) and wrong (1) human takes")
    fk = HandFK.from_env(); x, owners = take_windows(takes, fk, win, stride)
    cv = cross_validate(x, owners, takes, C); cv["session_leakage_check"] = leakage_auc(x, owners, takes, C)
    y = np.array([takes[i]["label"] for i in owners]); mean, std, clf = _fit(x, y, C)
    payload = dict(mean=mean, std=std, coef=clf.coef_[0], intercept=clf.intercept_[0],
                   feature_names=np.asarray([n + stat for stat in ("_mean", "_std") for n in HandFK.names()]),
                   win=np.array(win), stride=np.array(stride), cv_report=np.array(json.dumps(cv, ensure_ascii=False)))
    np.savez(out, **payload)
    if report_path:
        Path(report_path).write_text(json.dumps(cv, ensure_ascii=False, indent=2))
    return cv


def load_model(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in ("mean", "std", "coef", "intercept", "win", "stride")}


def motion_metrics(obs, ach, want):
    ach = np.asarray(ach, bool); want = np.asarray(want, bool)
    active = ach.sum()
    wrong = (ach & ~want).sum() / active if active else 0.0
    adjacent = np.zeros_like(want)
    adjacent[:, 1:] |= want[:, :-1]; adjacent[:, :-1] |= want[:, 1:]
    adj_wrong = (ach & ~want & adjacent).sum() / active if active else 0.0
    q = np.concatenate([obs[:, 2:24], obs[:, 28:50]], 1)
    jerk = float(np.median(np.abs(np.diff(q, n=3, axis=0)).mean(1)) * 20 ** 3) if len(q) >= 4 else 0.0
    return float(wrong), float(adj_wrong), jerk


def _clip_score(obs, model, fk):
    feat = fk.features(np.asarray(obs, np.float32)[:, :104]).detach().cpu().numpy()
    # Evaluation clips are normally much longer than a window.  For a short diagnostic clip, one whole-clip window is
    # preferable to returning an undefined score.
    x = _windows(feat, np.zeros(len(feat), int), int(model["win"]), int(model["stride"]))
    if not len(x):
        x = np.concatenate([feat.mean(0), feat.std(0)])[None]
    return float(1 - probabilities(model, x).mean())


def _summary(rows):
    if not rows:
        return None
    rng = np.random.default_rng(0); n = len(rows); draw = rng.integers(0, n, (2000, n))
    out = {}
    for k in ("hand_likeness", "wrong_rate", "adj_wrong_rate", "jerk"):
        values = np.array([r[k] for r in rows]); boots = values[draw].mean(1)
        out[k] = float(values.mean())
        out[k + "_ci95"] = [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]
    out["n_clips"] = n
    return out


def score(model_path, rollout_paths, out, human_dirs=None):
    model, fk, clips = load_model(model_path), HandFK.from_env(), []
    for rp in rollout_paths:
        z = np.load(rp); n_seen = int(z["n_seen"]); files = z["files"]
        for i, name in enumerate(files):
            obs, ach, want = z[f"obs_{i}"].astype(np.float32), z[f"ach_{i}"], z[f"want_{i}"]
            wr, ar, jerk = motion_metrics(obs, ach, want)
            clips.append({"rollout": str(rp), "clip": str(name), "split": "seen" if i < n_seen else "unseen",
                          "hand_likeness": _clip_score(obs, model, fk), "wrong_rate": wr,
                          "adj_wrong_rate": ar, "jerk": jerk})
    result = {"clips": clips, "unseen": _summary([r for r in clips if r["split"] == "unseen"])}
    if human_dirs:
        human = load_human(human_dirs); rows = []
        for t in human:
            rows.append({"hand_likeness": _clip_score(t["obs"], model, fk), "wrong_rate": 0.0,
                         "adj_wrong_rate": 0.0, "jerk": motion_metrics(t["obs"], t["ach"], t["ach"])[2], "label": t["label"]})
        result["human_reference"] = {str(label): _summary([r for r in rows if r["label"] == label]) for label in (0, 1)}
    Path(out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train"); t.add_argument("--dirs", required=True); t.add_argument("--out", required=True); t.add_argument("--win", type=int, default=20); t.add_argument("--stride", type=int, default=10); t.add_argument("--C", type=float, default=1.0); t.add_argument("--report")
    s = sub.add_parser("score"); s.add_argument("--model", required=True); s.add_argument("--rollouts", nargs="+", required=True); s.add_argument("--out", required=True); s.add_argument("--human", default="")
    a = ap.parse_args(argv)
    if a.command == "train": train(_paths(a.dirs), a.out, a.win, a.stride, a.C, a.report)
    else: score(a.model, [Path(p) for p in a.rollouts], a.out, _paths(a.human))


if __name__ == "__main__":
    main()
