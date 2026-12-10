"""Exact phrase-level hand-position and fingering planning."""

from __future__ import annotations

from itertools import combinations
from math import ceil, floor

import numpy as np


_EPS = 1e-12


def _assignments(keys, fingers, key_y, off, reach):
    """Yield (key->finger, lo, hi) order-preserving feasible assignments."""
    ordered_keys = sorted(keys, key=lambda k: key_y[k])
    ordered_fingers = sorted(fingers, key=lambda f: off[f])
    if len(ordered_keys) > len(ordered_fingers):
        return
    for chosen in combinations(ordered_fingers, len(ordered_keys)):
        lo, hi = -float("inf"), float("inf")
        mapping = {}
        for key, finger in zip(ordered_keys, chosen):
            r = reach[finger] if isinstance(reach, dict) else reach
            centre = float(key_y[key]) - float(off[finger])
            lo = max(lo, centre - r)
            hi = min(hi, centre + r)
            mapping[key] = finger
        if lo <= hi + _EPS:
            yield mapping, lo, hi


def _grid_points(lo, hi, grid):
    if grid <= 0:
        raise ValueError("grid must be positive")
    first = ceil((lo - _EPS) / grid)
    last = floor((hi + _EPS) / grid)
    if first > last:
        return (float((lo + hi) / 2.0),)
    return tuple(float(i * grid) for i in range(first, last + 1))


def _choose_kept(group, key_y, fingers, off, reach, keep):
    """Return input-note indices retained by the required minimum-drop rule."""
    n = len(group)
    candidates = []
    # Descending retained count makes the first nonempty candidate set minimum-drop.
    for retained_count in range(n, -1, -1):
        for retained_pos in combinations(range(n), retained_count):
            keys = {group[p][2] for p in retained_pos}
            if not keys or any(_assignments(keys, fingers, key_y, off, reach)):
                candidates.append(retained_pos)
        if candidates:
            break
    if keep not in ("high", "low"):
        raise ValueError("keep must be 'high' or 'low'")

    def rank(pos):
        ys = sorted((float(key_y[group[p][2]]) for p in pos), reverse=(keep == "high"))
        span = (max(ys) - min(ys)) if ys else 0.0
        # For equal preference lists, prefer the wider retained span.
        return tuple(ys) + (span,)

    return set(max(candidates, key=rank))


def plan(notes, key_y, off, reach, move_steps, dwell=2, w_late=10.0,
         w_shift=1.0, w_dist=0.5, w_drop=100.0, keep="high", grid=0.001,
         w_cut=0.0):
    """Compute an exact minimum-cost segmentation, fingering, and anchor plan."""
    if not off:
        raise ValueError("off must contain at least one finger")
    if any(t1 <= t0 for t0, t1, _ in notes):
        raise ValueError("each note must have t1 > t0")
    fingers = tuple(off)
    if len(set(off.values())) != len(off):
        raise ValueError("finger offsets must be distinct")
    if isinstance(reach, dict) and set(reach) != set(off):
        raise ValueError("reach dict must have exactly the finger ids in off")
    if not notes:
        return {"windows": [], "notes": [], "cost": 0.0}

    # Group input indices by onset, retaining chronological group order.
    by_time = {}
    for i, note in enumerate(notes):
        by_time.setdefault(note[0], []).append((i, note))
    raw_groups = [by_time[t] for t in sorted(by_time)]
    note_result = [{"t0": t0, "t1": t1, "key": key, "finger": -1, "window": -1}
                   for t0, t1, key in notes]
    groups = []
    dropped = 0
    for raw in raw_groups:
        group = [note for _, note in raw]
        kept_pos = _choose_kept(group, key_y, fingers, off, reach, keep)
        kept = [raw[p] for p in range(len(raw)) if p in kept_pos]
        dropped += len(raw) - len(kept)
        # Empty groups have no effect on windowing, but do contribute drop cost.
        if kept:
            groups.append(kept)
    if not groups:
        return {"windows": [], "notes": note_result, "cost": float(w_drop * dropped)}

    onset = [group[0][1][0] for group in groups]
    n = len(groups)
    # With cut cost, states[end][(start, anchor)] retains the window start:
    # it determines which held notes may be cut by the following transition.
    # The zero-cut default keeps the original anchor-only state and tie behavior.
    states = [dict() for _ in range(n)]
    move_cache = {}

    def move_cost(distance):
        # Grid anchors make distances recur heavily; cache also preserves arbitrary callables.
        # Do not round here: a user function may have an intentional threshold at
        # a representable floating-point value.
        key = float(distance)
        if key not in move_cache:
            value = int(move_steps(float(distance)))
            if value < 0:
                raise ValueError("move_steps must return a non-negative integer")
            move_cache[key] = value
        return move_cache[key]

    for g0 in range(n):
        # These predecessor states do not change as this start position grows.
        # Reusing each anchor's transition row is important when several window
        # endings/assignments admit the same grid anchor.
        if g0:
            prev = states[g0 - 1]
            prev_nodes = list(prev.values())
            prev_anchors = np.fromiter((node[3] for node in prev_nodes), dtype=float)
            prev_costs = np.fromiter((node[0] for node in prev_nodes), dtype=float)
            prev_ends = [node[2][5] for node in prev_nodes]
            available = onset[g0] - 1 - (onset[g0 - 1] + dwell)
            transition_rows = {}
        keys = set()
        for g1 in range(g0, n):
            keys.update(note[2] for _, note in groups[g1])
            if len(keys) > len(fingers):
                break
            ends = np.array(sorted(note[1] for group in groups[g0:g1 + 1]
                                   for _, note in group), dtype=float)
            suffix = np.r_[np.cumsum(ends[::-1])[::-1], 0.0]
            for mapping, lo, hi in _assignments(keys, fingers, key_y, off, reach):
                anchors = _grid_points(lo, hi, grid)
                window = (g0, g1, mapping, float(lo), float(hi), (ends, suffix))
                if g0 == 0:
                    for anchor in anchors:
                        state_key = (g0, anchor) if w_cut else anchor
                        old = states[g1].get(state_key)
                        if old is None or 0.0 < old[0]:
                            states[g1][state_key] = (0.0, None, window, anchor)
                    continue
                if not prev:
                    continue
                for anchor in anchors:
                    row = transition_rows.get(anchor)
                    if row is None:
                        distances = np.abs(prev_anchors - anchor)
                        needs = np.fromiter((move_cost(d) for d in distances), dtype=float,
                                            count=len(distances))
                        late = np.maximum(0.0, needs - available)
                        move_starts = np.maximum(onset[g0 - 1] + dwell,
                                                 onset[g0] - 1 - needs)
                        cuts = np.zeros(len(distances))
                        if w_cut:
                            for i in np.flatnonzero(distances > 0.0):
                                prev_end_times, prev_suffix = prev_ends[i]
                                first = np.searchsorted(prev_end_times, move_starts[i], side="right")
                                cuts[i] = (prev_suffix[first]
                                           - (len(prev_end_times) - first) * move_starts[i])
                        costs = (prev_costs + w_shift + w_late * late
                                 + w_dist * distances * 100.0 + w_cut * cuts)
                        p = int(np.argmin(costs))
                        row = (float(costs[p]), p)
                        transition_rows[anchor] = row
                    value, p = row
                    state_key = (g0, anchor) if w_cut else anchor
                    old = states[g1].get(state_key)
                    if old is None or value < old[0] - _EPS:
                        states[g1][state_key] = (value, prev_nodes[p], window, anchor)

    if not states[-1]:  # Defensive: individual retained groups were feasible.
        raise RuntimeError("no feasible plan")
    final = min(states[-1].values(), key=lambda node: node[0])
    chosen = []
    node = final
    while node is not None:
        chosen.append(node)
        node = node[1]
    chosen.reverse()

    windows = []
    for wi, node in enumerate(chosen):
        _, _, window, anchor = node
        g0, g1, mapping, lo, hi, _ = window
        late = 0
        cut = 0
        if wi:
            previous_anchor = windows[-1]["anchor"]
            available = onset[g0] - 1 - (onset[g0 - 1] + dwell)
            distance = abs(anchor - previous_anchor)
            need = move_cost(distance)
            late = max(0, need - available)
            if distance > 0:
                move_start = max(onset[g0 - 1] + dwell, onset[g0] - 1 - need)
                ends, suffix = node[1][2][5]
                first = np.searchsorted(ends, move_start, side="right")
                cut = suffix[first] - (len(ends) - first) * move_start
        windows.append({"g0": g0, "g1": g1, "fingers": dict(mapping), "anchor": anchor,
                        "interval": (lo, hi), "late": int(late), "cut": int(cut)})
        for gi in range(g0, g1 + 1):
            for index, (_, _, key) in groups[gi]:
                note_result[index]["finger"] = mapping[key]
                note_result[index]["window"] = wi
    return {"windows": windows, "notes": note_result,
            "cost": float(final[0] + w_drop * dropped)}
