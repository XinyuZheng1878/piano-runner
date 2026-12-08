"""Fixed held-out eval set for FB runs: one 8 s segment from each of 40 PIG source pieces that no SAC expert played.

The first are the (up to 10) clips the old rule picked (train_fb.py without --eval-clips), so old curves stay comparable;
the rest are drawn with rng(1), one random segment each. train_fb.py --eval-clips removes every segment of
these pieces from the training pool. Human-MIDI pieces are checked by name (--human-names: one take name per line).

usage: python fb/make_eval_set.py --expert-clips 470,283,29,186,321,333,137,64,261,120,507,460 --out out/eval_clips.json
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=str(Path(__file__).resolve().parents[1] / "out/clips.json"))
    ap.add_argument("--expert-clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--human-names", default="")
    ap.add_argument("--exclude", default="berceuse,minuet", help="name parts of pieces that may also be in the human takes (摇篮曲, 小步舞曲)")
    a = ap.parse_args()
    clips = json.load(open(a.clips))["clips"]
    used = {clips[int(i)]["file"] for i in a.expert_clips.split(",")}
    cand = [c for c in clips if c["file"] not in used]
    excl = [x for x in a.exclude.split(",") if x]
    old_all = [cand[i] for i in np.random.default_rng(0).choice(len(cand), 10, replace=False)]
    cand = [c for c in cand if not any(x in c["file"] for x in excl)]
    old = [c for c in old_all if c in cand]
    have = {c["file"] for c in old}
    rest = sorted({c["file"] for c in cand} - have)
    rng = np.random.default_rng(1)
    pick = [rest[i] for i in rng.choice(len(rest), a.n - len(old), replace=False)]
    new = []
    for f in pick:
        segs = [c for c in cand if c["file"] == f]
        new.append(segs[rng.integers(len(segs))])
    ev = old + new
    files = sorted(c["file"] for c in ev)
    assert len(set(files)) == a.n and not used & set(files)
    clash = []
    if a.human_names:
        stem = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().split("-")[0].replace(".proto", ""))
        pig = {stem(f): f for f in files}
        for name in open(a.human_names, encoding="utf-8"):
            h = re.sub(r"[^a-z0-9]", "", name.lower())
            clash += [pig[p] for p in pig if p and len(p) > 5 and p in h]
    out = dict(clips=ev, n_pieces=len(files), expert_pieces=sorted(used), excluded_name_parts=excl,
               old_rule_kept=len(old),
               pieces_sha256=hashlib.sha256("\n".join(files).encode()).hexdigest(),
               train_pool_segments=sum(c["file"] not in set(files) for c in clips), human_name_clash=sorted(set(clash)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}, indent=1))


if __name__ == "__main__":
    main()
