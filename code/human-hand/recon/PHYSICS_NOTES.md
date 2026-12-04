# Physics replay of the human takes

Metric: `note_eval.py`. A note starts when a key first crosses 80% of its travel, and it is matched to the same MIDI pitch within 3 camera frames.

## Current default (pilot 20261202 哈农 No.1 take 01, 467 notes)

| | per-note F1 | onsets / matched | tip deviation median |
|---|---|---|---|
| kinematic (pose only) | 0.997 | | |
| **physics, default** | **0.987** (0.991 at 50%, 0.976 at 90% threshold) | 463 / 459 | 1.9 mm |

The default has three parts. All of them are on the reconstruction or the hand model; nothing reads MIDI during the simulation.

1. `depenetrate.py`, after the IK fit. In 826 of 1119 frames, a resting finger's distal segment sat 2–5 mm inside a key that was not sounding. A real finger cannot be there. The finger joints (not the wrist) are moved the least amount that puts it back on the key surface (0.5 mm). Fingers still rest on the keys; the median joint change is 0.3°.
2. `midi_guide.refine(press=0.003)`. A pressing finger aims 3 mm below the key bed, which stands for the downward force a pianist uses. The key bed stops it.
3. `replay.physical(mode="prescribed")`.
   - The hands follow the fitted pose exactly, and the keys move only through contact.
   - The finger pads are slightly compliant: hand geom `solref="0.004 1" solimp="0.5 0.95 0.004"` in `human_hand.py`.
   - The actuators get the same reference. Earlier this variant left `ctrl` at 0, so the actuators fought the prescribed pose and the keys chattered (F1 0.52).

Ablation (with press=3 mm): without depenetration 0.970; with MuJoCo's default contact 0.975; full 0.987.

## Fitting for hard pieces (v3, 2026-12-04)

The first 20261202 batch (138 takes) scored per-note F1 0.94 median, with 63 takes below 0.9. Hanon was fine; Czerny,
Bach, Mozart and Brahms were not. Four fitting causes, each fixed in `fit_hand.py` / `midi_guide.py` / `depenetrate.py`
/ `human_hand.py`:

1. The IK warm start sat in a wrong whole-hand pose for a whole take (right hand 30–45 mm off). `restart`: when a hand
   is more than 10 mm off, it is fitted again from a flat hand placed on the wrist and knuckles; the better fit is kept.
2. A twisted thumb (or little finger) stayed twisted. `refinger`: a finger more than 8 mm off is solved alone from
   8 start poses; the best is kept.
3. The fingertips that play a note weigh 10, other tips 3, other keypoints 1 (`refine(with_pressing=True)` tells
   which tips play). Thumb rotation ±69° (was ±46°), thumb MCP flexion to 86° (was 69°), finger spread ±29° (was ±20°):
   a pianist's stretch; the old limits held the thumb and little finger off their keys.
4. `depenetrate` moved the playing fingers off their keys when another part of them touched a neighbouring key. The
   playing fingers are now kept as they are. A playing fingertip is centred on its key within 3 mm (2 mm on black).

Five low takes (per-note F1 physics, before → after): 车尔尼599 33S take 15 0.35 → 0.92, 巴赫 BWV847 26S take 3
0.39 → 0.93, 莫扎特 K330 1M1S take 3 0.72 → 0.93, 车尔尼599 58S take 2 0.52 → 0.80, 哈农 36S take 2 0.988 → 0.995.
Guarded by `test_ik_recovery.py`.

Remaining errors on 车尔尼599 58S: the thumb's base segment sits inside the key it plays and holds it up. Moving any
non-fingertip part out of every key (keeping the playing tips fixed) made all five takes worse, so it is not used.

## Not adopted
- Finite-force actuator tracking (`mode="actuator"`). The whole hand sags about 5 mm under gravity at the wrist actuators. Resting fingers re-press keys shortly after release. It plateaus at 0.88–0.91 for any finger, wrist or press setting tried (finger kp 3–100, wrist kp 800–30000).
- Heavier key springs, onset hysteresis, higher distal damping, gravity compensation, inverse-dynamics feed-forward, and 0.65× finger radius were all at or below the actuator baseline (Codex rounds 1–3).
- A deeper press target (5 or 8 mm below the key bed) made the hard takes worse.
