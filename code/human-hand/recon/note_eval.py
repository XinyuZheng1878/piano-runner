"""Note-onset evaluation shared by the replay and take pipeline.

Unlike ``replay.f1`` this deliberately scores musical events, not the number
of frames for which a key was held.  This makes a bounce/re-strike visible as
an extra false-positive note.
"""
import argparse
import json
import numpy as np


def onsets_from_depression(depression, threshold=0.8):
    """Return sorted ``(frame, key)`` rising crossings of a key depression roll.

    ``depression`` is fractional key travel, with shape ``(frames, 88)``.
    A boolean pressed roll is accepted too, which is useful for old results.
    """
    pressed = np.asarray(depression) >= threshold
    if pressed.ndim != 2:
        raise ValueError("depression must have shape (frames, keys)")
    rise = pressed.copy()
    if len(rise):
        rise[1:] &= ~pressed[:-1]
    return [tuple(map(int, x)) for x in np.argwhere(rise)]


def midi_onsets(path, times, nkeys=88):
    """MIDI note starts represented on the supplied video-frame clock."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    out = []
    for inst in pm.instruments:
        for note in inst.notes:
            key = note.pitch - 21
            if 0 <= key < nkeys:
                # nearest camera frame is the least biased discretisation of
                # an event that happened between two camera frames.
                frame = int(np.argmin(np.abs(np.asarray(times) - note.start)))
                out.append((frame, int(key)))
    return sorted(out)


def greedy_match(predicted, reference, tolerance=3):
    """Match same-key events once, nearest in time, within ``tolerance`` frames."""
    remaining = set(range(len(reference)))
    matched = []
    for pi, (pf, pk) in enumerate(predicted):
        candidates = [ri for ri in remaining if reference[ri][1] == pk and abs(reference[ri][0] - pf) <= tolerance]
        if candidates:
            ri = min(candidates, key=lambda i: (abs(reference[i][0] - pf), reference[i][0]))
            remaining.remove(ri)
            matched.append((pi, ri))
    return matched


def evaluate(depression, midi_path, times, threshold=0.8, tolerance=3):
    """Per-note precision/recall/F1 from physical key travel and recorded MIDI."""
    predicted = onsets_from_depression(depression, threshold)
    reference = midi_onsets(midi_path, times, np.asarray(depression).shape[1])
    pairs = greedy_match(predicted, reference, tolerance)
    matched = len(pairs)
    precision = matched / max(len(predicted), 1)
    recall = matched / max(len(reference), 1)
    return dict(notes=len(reference), onsets=len(predicted), matched=matched,
                precision=float(precision), recall=float(recall),
                f1=float(2 * precision * recall / max(precision + recall, 1e-12)))


def main():
    ap = argparse.ArgumentParser(description="Score key-travel onsets against a MIDI file")
    ap.add_argument("depression", help=".npy/.npz array (frames, 88), fractional travel")
    ap.add_argument("midi")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--tolerance", type=int, default=3)
    a = ap.parse_args()
    x = np.load(a.depression)
    if hasattr(x, "files"):
        x = x["depression"] if "depression" in x.files else x[x.files[0]]
    times = a.t0 + np.arange(len(x)) / a.fps
    print(json.dumps(evaluate(x, a.midi, times, a.threshold, a.tolerance), indent=1))


if __name__ == "__main__":
    main()
