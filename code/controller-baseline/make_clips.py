"""Cut the training pieces (benchmark pieces held out) into consecutive CLIP-second clips for specialists.

usage: PYTHONPATH=omnipiano-setup:controller-baseline <env>/bin/python controller-baseline/make_clips.py [seconds] [out.json]
Each clip keeps the per-hand category of its hardest 2-s window, so clips can be sampled by difficulty.
"""
import json, sys
from pathlib import Path
import segments as S
from robopianist import music


def main(clip=8.0, out="controller-baseline/out/clips.json"):
    held = S.held_out_files(); clips = []
    for f in sorted(Path(music._PIG_DIR).glob("*.proto")):
        if f.name in held:
            continue
        notes, dur = S.notes_of(str(f)); t = 0.0
        while t + clip <= dur + 1e-6:
            win = [n for n in notes if t <= n[2] < t + clip]
            if len(win) >= 4:
                subs = [s for s in S.segment_piece(f.name, notes, dur) if t <= s["t0"] and s["t1"] <= t + clip]
                cat = max((s["category"] for s in subs), key=S.CATS.index) if subs else "single"
                clips.append(dict(file=f.name, t0=round(t, 3), t1=round(t + clip, 3), n_notes=len(win),
                                  category=cat, notes_per_s=round(len(win) / clip, 2)))
            t += clip
    Path(out).write_text(json.dumps(dict(clip_seconds=clip, n=len(clips), clips=clips), indent=1, ensure_ascii=False))
    print(len(clips), "clips of", clip, "s ->", out)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 8.0, sys.argv[2] if len(sys.argv) > 2 else "controller-baseline/out/clips.json")
