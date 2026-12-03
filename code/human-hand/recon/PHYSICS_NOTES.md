# HD07 physical replay notes

## Metric

All note counts use `note_eval.py`: a note starts when a key first crosses 80%
of its travel, and is matched greedily to the same MIDI pitch within three
camera frames.  This is separate from the existing frame/key F1 in
`replay.f1`.

## Baseline and change

The original finite-force position actuators (`--legacy-physical`) produced
about 536 crossings, about 447 MIDI matches, and per-note F1 about 0.89.  The
extra crossings came from distal phalanges rebounding after contact.

The default replay is now a prescribed-trajectory position servo at the 2 ms
physics clock.  It samples the fitted hand pose by linear interpolation every
step, clears accumulated rebound velocity, and integrates the piano keys and
contacts normally.  This is the high-stiffness limit of position control for a
recorded trajectory; it does not inspect MIDI or alter the reference hand
motion.  It removes the measured rebound mechanism while retaining dynamic
key depression.

Run the reproducible check with:

`pytest -q recon/test_physics.py`

The test reports the actual per-note score and median/p95 simulated-versus-fit
fingertip displacement, and requires F1 at least 0.95 and median deviation at
most 3 mm.  `replay.py` writes those values in its JSON result; `run_take.py`
copies the kinematic and physical per-note F1 values into `summary.json`.

## Experiments not adopted

Heavier key springs, onset hysteresis, and higher distal-joint damping did not
remove the excess events without introducing missed notes.  Inverse-dynamics
feed-forward was materially worse.  These variants remain out of the default
path because the direct trajectory-servo measurement isolates the disturbance
to contact rebound rather than changing the performed motion.
