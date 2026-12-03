# HD07 physical replay notes

## Metric

All note counts use `note_eval.py`: a note starts when a key first crosses 80%
of its travel, and is matched greedily to the same MIDI pitch within three
camera frames.  This is separate from the existing frame/key F1 in
`replay.f1`.

## Baseline and change

The original finite-force position actuators (default, `--physical-mode actuator`) produced
536 crossings, 447 MIDI matches, and per-note F1 0.8913.  The extra crossings
came from distal phalanges rebounding after contact.

### Baseline event audit

The 536 actuator-mode crossings split into 447 greedy MIDI matches, 12
same-key re-strikes while that MIDI note is still held, 27 crossings on a
neighbour while another key is active, and 50 crossings with no nearby active
MIDI note.  Of the 20 missed MIDI notes, none is missed by kinematics: all 20
are physics-only misses.  The dominant error is consequently not re-triggering
but unintended resting/adjacent-finger contact.

For the unmatched categories the median peak key travel was 0.93--0.94 of full
travel (p95 1.00), so they are genuine depressions, not threshold noise.  The
replay diagnostics now retain the contacting hand body for every key/frame in
`contact_segments`, alongside `key_peak_depression`; this identifies the
individual distal segment during each event rather than guessing from the
nearest fingertip.

The `--physical-mode prescribed` variant is a prescribed-trajectory position servo at the 2 ms
physics clock.  It samples the fitted hand pose by linear interpolation every
step, clears accumulated rebound velocity, and integrates the piano keys and
contacts normally.  This is the high-stiffness limit of position control for a
recorded trajectory; it does not inspect MIDI or alter the reference hand
motion.  It removes the measured rebound mechanism while retaining dynamic
key depression.

On the supplied pilot, the initial prescribed-trajectory experiment produced
1,092 crossings, 403 matches, F1 0.5170, median tip error 2.20 mm and p95
11.44 mm.  It therefore does **not** meet the acceptance target and is kept
only as an explicit, measured comparison rather than being presented as a
validated fix.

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

Additional measured checks in this round: multiplying piano-joint damping by
1.5 reduced crossings to 526 but also reduced matches to 445 (F1 0.8963);
5x radius reduction of all hand capsules reduced crossings to 503 but matches
to 425 (F1 0.8763).  Neither is an acceptable correction: the former does not
address the dominant off-note contact and the latter shrinks anatomically
meaningful pads while losing intended presses.

### Third-round tracking checks

The 77 dominant off-note events are concentrated in distal bodies: right ring
DIP 17, right index DIP 16, left thumb IP 12, left ring DIP 14, and left/right
index DIP 10.  This confirms that they are contact-body tracking errors rather
than a MIDI timing artefact.

Gravity-only generalized-force compensation was tested at every 2 ms tick
using `mj_rne` with zero velocity/acceleration and applying the resulting
hand-joint gravity load only.  It produced 591 onsets, 441 matches, F1 0.8336,
and median tip error 7.86 mm (the opposite sign produced 329/263/F1 0.6608).
It is therefore not enabled: this hand/piano coordinate convention and contact
model are not suffering a simple unsupported-gravity sag.
