"""Cut PIG pieces into short training segments and label each by the kind of hand action it needs.

usage: PYTHONPATH=omnipiano-setup <env>/bin/python controller-baseline/segments.py [out.json]

Pieces used by any registered OmniPiano benchmark task are held out (never cut for training).
A segment is a WINDOW-second slice of one piece. Per hand, from the human (PIG) fingering:
  chord  = the hand starts >= 2 notes together (onsets within CHORD_TOL)
  shift  = the hand has to move: the thumb position implied by key + finger (in white-key units)
           spreads over more than SHIFT_WHITE keys inside the window
Each hand gets one of single / chord / shift / chord+shift; the segment's category is the harder of
its two hands (order as listed), which is what the training sampler balances on.
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import omnipiano  # noqa: F401  (must come first: fills the registry, avoids a circular import)
from robopianist import music, suite
from omnipiano.envs import registration as R

WINDOW, STRIDE, MIN_NOTES = 2.0, 1.0, 3
CHORD_TOL, SHIFT_WHITE, FAST_IOI = 0.03, 3.0, 0.15
CATS = ("single", "chord", "shift", "chord+shift")
_WHITE = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4, 9: 5, 11: 6}  # pitch class -> white index; black keys sit halfway


def white_pos(pitch):
    o, pc = divmod(pitch, 12)
    return 7 * o + (_WHITE[pc] if pc in _WHITE else _WHITE[pc - 1] + 0.5)


def held_out_files():
    names = {s.base_env_name for s in R._registry.values()}
    out = set()
    for n in names:
        key = suite._ALL_DICT.get(n)
        f = music._PIG_NAME_TO_FILE.get(key)
        if f is not None:
            out.add(Path(f).name)
    return out


def notes_of(path):
    m = music.load(path)
    return [(n.pitch, int(n.part), n.start_time, n.end_time) for n in m.seq.notes], m.duration


def hand_stats(ns, rh):
    """ns: notes of one hand in the window -> (chord, shift, min inter-onset interval)."""
    if not ns:
        return False, False, np.inf
    on = np.array(sorted(n[2] for n in ns))
    groups = np.split(on, np.flatnonzero(np.diff(on) > CHORD_TOL) + 1)
    chord = any(len(g) >= 2 for g in groups)
    f = np.array([n[1] % 5 for n in ns])  # 0 = thumb ... 4 = little finger
    wp = np.array([white_pos(n[0]) for n in ns])
    anchor = wp - f if rh else wp + f      # right thumb is the lowest finger, left thumb the highest
    shift = float(anchor.max() - anchor.min()) > SHIFT_WHITE
    starts = np.array([g[0] for g in groups])
    ioi = float(np.diff(starts).min()) if len(starts) > 1 else np.inf
    return chord, shift, ioi


def segment_piece(fname, notes, duration):
    segs = []
    t = 0.0
    while t + WINDOW <= duration + 1e-6:
        win = [n for n in notes if t <= n[2] < t + WINDOW]
        if len(win) >= MIN_NOTES:
            rh = [n for n in win if n[1] < 5]; lh = [n for n in win if n[1] >= 5]
            cr, sr, ir = hand_stats(rh, True); cl, sl, il = hand_stats(lh, False)
            rc = CATS[int(cr) + 2 * int(sr)] if rh else None
            lc = CATS[int(cl) + 2 * int(sl)] if lh else None
            cat = max((c for c in (rc, lc) if c), key=CATS.index)
            segs.append(dict(file=fname, t0=round(t, 3), t1=round(t + WINDOW, 3), n_notes=len(win),
                             category=cat, rh=rc, lh=lc, two_hands=bool(rh and lh), fast=min(ir, il) < FAST_IOI,
                             notes_per_s=round(len(win) / WINDOW, 2)))
        t += STRIDE
    return segs


def main(out):
    held = held_out_files()
    files = sorted(Path(music._PIG_DIR).glob("*.proto"))
    train, test = [], []
    for f in files:
        notes, dur = notes_of(str(f))
        (test if f.name in held else train).extend(segment_piece(f.name, notes, dur))
    def stats(segs):
        c = Counter(s["category"] for s in segs); n = len(segs)
        h = Counter(x for s in segs for x in (s["rh"], s["lh"]) if x); nh = sum(h.values())
        return dict(n=n, by_category={k: [c[k], round(100 * c[k] / max(n, 1), 1)] for k in CATS},
                    per_hand={k: round(100 * h[k] / max(nh, 1), 1) for k in CATS},
                    two_hands_pct=round(100 * np.mean([s["two_hands"] for s in segs]), 1),
                    fast_pct=round(100 * np.mean([s["fast"] for s in segs]), 1),
                    median_notes_per_s=float(np.median([s["notes_per_s"] for s in segs])))
    res = dict(params=dict(window=WINDOW, stride=STRIDE, min_notes=MIN_NOTES, chord_tol=CHORD_TOL,
                           shift_white=SHIFT_WHITE, fast_ioi=FAST_IOI),
               held_out_pieces=sorted(held), n_pieces=len(files),
               train=stats(train), held_out=stats(test), train_segments=train)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "train_segments"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "controller-baseline/out/segments.json")
