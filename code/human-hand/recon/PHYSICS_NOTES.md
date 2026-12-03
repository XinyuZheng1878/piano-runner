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

## Not adopted
- Finite-force actuator tracking (`mode="actuator"`). The whole hand sags about 5 mm under gravity at the wrist actuators. Resting fingers re-press keys shortly after release. It plateaus at 0.88–0.91 for any finger, wrist or press setting tried (finger kp 3–100, wrist kp 800–30000).
- Heavier key springs, onset hysteresis, higher distal damping, gravity compensation, inverse-dynamics feed-forward, and 0.65× finger radius were all at or below the actuator baseline (Codex rounds 1–3).
- Tighter centring of pressing fingers on their key had no effect.
