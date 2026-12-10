import itertools
import random

import numpy as np

from phrase_dp9 import _assignments, _choose_kept, _grid_points, plan


def layout(n=32):
    """Real-ish semitone layout: white keys 23.5 mm apart, black halfway."""
    white = 0
    ys = []
    for k in range(n):
        pc = k % 12
        ys.append((white - 1) * .0235 + .01175 if pc in {1, 3, 6, 8, 10} else white * .0235)
        if pc not in {1, 3, 6, 8, 10}:
            white += 1
    return ys


def brute(notes, key_y, off, reach, move_steps, dwell, w_late, w_shift, w_dist,
          w_drop, w_cut, keep, grid):
    """Small independent exhaustive enumerator over windows and their choices."""
    grouped = {}
    for i, note in enumerate(notes):
        grouped.setdefault(note[0], []).append((i, note))
    groups, dropped = [], 0
    for _, raw in sorted(grouped.items()):
        chosen = _choose_kept([n for _, n in raw], key_y, tuple(off), off, reach, keep)
        kept = [raw[p] for p in range(len(raw)) if p in chosen]
        dropped += len(raw) - len(kept)
        if kept:
            groups.append(kept)
    fingers = tuple(off)
    starts = [x[0][1][0] for x in groups]
    options = {}
    for a in range(len(groups)):
        keys = set()
        for b in range(a, len(groups)):
            keys.update(note[2] for _, note in groups[b])
            if len(keys) > len(fingers):
                break
            options[a, b] = []
            for mapping, lo, hi in _assignments(keys, fingers, key_y, off, reach):
                for anchor in _grid_points(lo, hi, grid):
                    options[a, b].append((anchor, mapping))

    best = float("inf")
    can_prune = min(w_late, w_shift, w_dist, w_cut) >= 0
    def visit(a, last_anchor, last_ends, cost):
        nonlocal best
        if can_prune and cost >= best:
            return
        if a == len(groups):
            best = min(best, cost)
            return
        for b in range(a, len(groups)):
            for anchor, _ in options.get((a, b), []):
                extra = 0
                if last_anchor is not None:
                    avail = starts[a] - 1 - (starts[a - 1] + dwell)
                    d = abs(anchor - last_anchor)
                    need = move_steps(d)
                    cut = 0 if d == 0 else sum(max(0, t1 - max(starts[a - 1] + dwell,
                                                                  starts[a] - 1 - need))
                                             for t1 in last_ends)
                    extra = w_shift + w_late * max(0, need - avail) + w_dist * d * 100 + w_cut * cut
                ends = [note[1] for group in groups[a:b + 1] for _, note in group]
                visit(b + 1, anchor, ends, cost + extra)
    visit(0, None, None, 0.0)
    return best + w_drop * dropped


def test_matches_bruteforce_for_200_random_small_instances():
    ys = layout()
    for seed in range(200):
        rng = random.Random(seed)
        nf = rng.randint(3, 5)
        off = {f: (f - (nf - 1) / 2) * .012 for f in range(nf)}
        notes = []
        for g in range(rng.randint(1, 6)):
            for key in rng.sample(range(7, 19), rng.randint(1, 3)):
                notes.append((g * rng.randint(1, 4), g * rng.randint(1, 4) + rng.randint(3, 10), key))
        # Rebuild times so notes intended as chords truly share their onset.
        notes = [(i // 3 * 3, i // 3 * 3 + 6, key) for i, (_, _, key) in enumerate(notes)]
        move = lambda d: 1 + int(d / .006)
        kwargs = dict(dwell=1, w_late=2.0, w_shift=1.3, w_dist=.4, w_drop=17.0,
                      keep="high", grid=.004)
        for w_cut in (0.0, 2.0):
            got = plan(notes, ys, off, .012, move, w_cut=w_cut, **kwargs)
            expected = brute(notes, ys, off, .012, move, w_cut=w_cut, **kwargs)
            assert np.isclose(got["cost"], expected), (seed, w_cut, got["cost"], expected)


def test_cut_cost_delays_split_past_a_long_held_note():
    ys = [0.0, .1, .2]
    off = {0: 0.0, 1: .1}
    notes = [(0, 1, 0), (3, 30, 1), (6, 7, 2)]
    common = dict(dwell=0, w_late=0.0, w_shift=0.0, w_dist=.1, grid=.01)
    without_cut = plan(notes, ys, off, {0: 0.0, 1: .08}, lambda d: 1, **common)
    with_cut = plan(notes, ys, off, {0: 0.0, 1: .08}, lambda d: 1, w_cut=2.0, **common)
    assert without_cut["windows"][0]["g1"] == 1
    assert with_cut["windows"][0]["g1"] == 0
    assert with_cut["windows"][1]["cut"] == 0


def test_scale_uses_one_window():
    ys = layout()
    off = {i: i * .0235 for i in range(5)}
    result = plan([(i * 10, i * 10 + 2, key) for i, key in enumerate((0, 2, 4, 5, 7))], ys, off, .001,
                  lambda d: 1 + int(d / .003))
    assert len(result["windows"]) == 1


def test_fast_far_scale_reports_lateness():
    ys = [i * .03 for i in range(20)]
    # The key span is wider than this five-finger rest pose, so a shift is required.
    off = {i: i * .0235 for i in range(5)}
    result = plan([(i, i + 1, key) for i, key in enumerate((0, 2, 4, 5, 7))], ys, off, .001,
                  lambda d: 1 + int(d / .003), dwell=0)
    assert sum(w["late"] for w in result["windows"]) > 0


def test_wide_chord_drops_highest_keys_by_keep_rule():
    ys = layout()
    off = {0: 0.0, 1: .0235, 2: .047}
    result = plan([(0, 2, k) for k in (0, 2, 4, 5)], ys, off, .001, lambda d: 1)
    kept = [x["key"] for x in result["notes"] if x["finger"] != -1]
    assert kept == [2, 4, 5]


def test_returned_windows_are_self_consistent():
    ys = layout()
    off = {i: i * .0235 for i in range(5)}
    notes = [(0, 2, 0), (0, 2, 2), (3, 5, 4), (4, 6, 5), (9, 11, 7)]
    result = plan(notes, ys, off, .002, lambda d: 1 + int(d / .005))
    for wi, win in enumerate(result["windows"]):
        lo, hi = win["interval"]
        assert lo - 1e-12 <= win["anchor"] <= hi + 1e-12
        pairs = sorted((ys[k], off[f]) for k, f in win["fingers"].items())
        assert [f for _, f in pairs] == sorted(f for _, f in pairs)
        assert len(set(win["fingers"].values())) == len(win["fingers"])
    for note in result["notes"]:
        if note["finger"] != -1:
            win = result["windows"][note["window"]]
            assert win["fingers"][note["key"]] == note["finger"]
