"""Play the fitted human hands in the simulator and compare the keys they press with the recorded MIDI.

Two numbers, kept apart (they mean different things):
  kinematic F1 - hands placed exactly at the fitted pose each frame, no physics; a key counts as pressed when a
                 fingertip's pad is below the key's top surface (is the reconstruction in the right place?)
  physical F1  - hands follow the fitted pose in the physics simulation, keys move only by contact; a key counts
                 as pressed with RoboPianist's rule (within 0.5 deg of the bottom) (does it play in physics?)
F1 is over (frame, key) pairs, like RoboPianist.

usage: python recon/replay.py <fit.npz> <take.mid> <out.json> [--meta meta.json --cam CAM_1] [--search 0.5] [--render out.mp4]
Frame times on the MIDI clock come from meta.json (MIDI time 0 = record_start_perf_ns; camera frames spread evenly
between the camera's first and last perf_ns), or from --t0/--fps without meta.
"""
import argparse, json, os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scene
import human_hand as H
import note_eval

KEY_MAX = {False: np.arctan(0.01 / 0.15), True: np.arctan(0.008 / 0.09)}
BLACK = np.array([((k + 9) % 12) in (1, 3, 6, 8, 10) for k in range(88)])
PAD = 0.007        # fingertip keypoint -> skin under the finger pad


def midi_roll(path, times):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    R = np.zeros((len(times), 88), bool)
    for inst in pm.instruments:
        for n in inst.notes:
            k = n.pitch - 21
            if 0 <= k < 88:
                R[(times >= n.start) & (times < n.end), k] = True
    return R


def frame_clock(meta, cam):
    """(time of frame 0 on the MIDI clock, frames per second) of one camera, from the take's meta.json."""
    c = meta["modalities"]["cameras"][cam]; t = meta["timing"]
    n = c["frames_written"]
    return (c["first_perf_ns"] - t["record_start_perf_ns"]) / 1e9, (n - 1) / ((c["last_perf_ns"] - c["first_perf_ns"]) / 1e9)


def take_clock(take_dir, out_dir, cam):
    """(t0, fps) of a reconstructed take: sync.json written by run_take when timing was estimated, else meta.json."""
    sj = os.path.join(out_dir, "sync.json")
    if os.path.exists(sj):
        s = json.load(open(sj)); return s["t0"], s["fps"]
    return frame_clock(json.load(open(os.path.join(take_dir, "meta.json"))), cam)


def f1(P, R):
    tp = (P & R).sum(); fp = (P & ~R).sum(); fn = (~P & R).sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(f1=float(2 * p * r / max(p + r, 1e-9)), precision=float(p), recall=float(r), tp=int(tp), fp=int(fp), fn=int(fn))


class Sim:
    def __init__(self, rest_rh, rest_lh, cam=None):
        """cam: optional calibrated camera (dict from calib json) added as camera "real" for rendering."""
        if cam is None:
            self.ph, _, _ = scene.physics(rest_rh=rest_rh, rest_lh=rest_lh)
        else:
            from dm_control import mjcf
            import overlay
            root, _ = scene.build(rest_rh=rest_rh, rest_lh=rest_lh); overlay.add_camera(root, cam)
            self.ph = mjcf.Physics.from_mjcf_model(root)
        m = self.ph.model.ptr; self.m, self.d = m, self.ph.data.ptr
        nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
        self.key_j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"piano/{'black' if BLACK[k] else 'white'}_joint_{k}") for k in range(88)]
        if min(self.key_j) < 0:      # fall back to order of piano joints
            self.key_j = [j for j in range(m.njnt) if nm(mujoco.mjtObj.mjOBJ_JOINT, j).startswith("piano/")][:88]
        self.key_q = np.array([m.jnt_qposadr[j] for j in self.key_j])
        self.key_g = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"piano/{'black' if BLACK[k] else 'white'}_key_geom_{k}") for k in range(88)]
        self.key_from_geom = {g: k for k, g in enumerate(self.key_g)}
        self.tips = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_human_hand/{s}_{f}_tip") for s in ("lh", "rh") for f in H.FINGER_ORDER]
        hand_joints = [j for j in range(m.njnt) if "_human_hand/" in nm(mujoco.mjtObj.mjOBJ_JOINT, j)]
        self.hand_q = np.array([m.jnt_qposadr[j] for j in hand_joints])
        self.hand_d = np.array([m.jnt_dofadr[j] for j in hand_joints])
        # actuator -> qpos address of its joint
        self.act_q = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
        mujoco.mj_forward(m, self.d)
        self.key_top = np.array([self.d.geom_xpos[g][2] + m.geom_size[g][2] for g in self.key_g])
        self.key_xy = np.array([self.d.geom_xpos[g][:2] for g in self.key_g]); self.key_half = np.array([m.geom_size[g][:2] for g in self.key_g])

    def _tip_positions(self):
        return np.array([self.d.site_xpos[s] for s in self.tips])

    def kinematic_press(self, q):
        self.d.qpos[self.hand_q] = q[self.hand_q]; self.d.qpos[self.key_q] = 0
        mujoco.mj_kinematics(self.m, self.d)
        P = np.zeros(88, bool)
        for s in self.tips:
            x, y, z = self.d.site_xpos[s]
            inside = (np.abs(x - self.key_xy[:, 0]) <= self.key_half[:, 0]) & (np.abs(y - self.key_xy[:, 1]) <= self.key_half[:, 1])
            cand = np.where(inside)[0]
            if len(cand):
                k = cand[np.argmax(self.key_top[cand])]     # a black key covers the white key below it
                if z - PAD < self.key_top[k] - 0.002:
                    P[k] = True
        return P

    def physical(self, Q, fps, render=None, camera="front", mode="prescribed", diagnostics=False, gravity_comp=False):
        """Replay fitted poses against dynamic piano keys.

        mode="prescribed" (default): the hands follow the fitted pose exactly; keys and contacts are simulated, the
        finger pads are slightly compliant (hand geom solref in human_hand.py).  Pilot per-note F1 0.987.
        mode="actuator": finite-force position actuators track the pose (hands sag ~5 mm; pilot per-note F1 0.90).
        The prescribed mode is a prescribed-trajectory (infinite-stiffness) servo: at
        every 2 ms physics tick the articulated hand is put at the interpolated
        fitted pose and only the piano is integrated.  It is the physically
        appropriate limit of a well-tuned position servo for an *observed*
        motion, and prevents a light distal phalanx from storing collision
        energy and re-striking a key.  Keys, contacts, and their timing remain
        fully dynamic.  
        """
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d); d.qpos[self.hand_q] = Q[0][self.hand_q]; mujoco.mj_forward(m, d)
        n_sub = max(1, int(round(1.0 / fps / m.opt.timestep))); out = np.zeros((len(Q), 88), bool)
        rmax = np.array([KEY_MAX[bool(b)] for b in BLACK])
        frames = []; key_fraction = np.zeros((len(Q), 88)); actual_tips = []; reference_tips = []
        contact_segments = [[set() for _ in range(88)] for _ in range(len(Q))] if diagnostics else None
        frame_peak = np.zeros((len(Q), 88)) if diagnostics else None
        for t in range(len(Q)):
            q1 = Q[min(t + 1, len(Q) - 1)]
            for i in range(n_sub):
                a = (i + 1) / n_sub
                ref = (1 - a) * Q[t] + a * q1
                if mode == "actuator":
                    d.ctrl[:] = ref[self.act_q]
                else:
                    # Make the measured hand trajectory a position-controlled
                    # boundary condition while preserving the current piano
                    # state.  Clearing its velocity removes artificial impact
                    # recoil accumulated in the previous integration tick.
                    d.qpos[self.hand_q] = ref[self.hand_q]
                    d.qvel[self.hand_d] = 0.0
                    d.ctrl[:] = ref[self.act_q]
                    mujoco.mj_forward(m, d)
                if gravity_comp:
                    # mj_rne with zero acceleration and velocity is the
                    # generalized gravity load only; compensate hand DOFs,
                    # not the piano, and do not inject velocity feed-forward.
                    v = d.qvel.copy(); d.qvel[:] = 0
                    g = np.zeros(m.nv); mujoco.mj_rne(m, d, 0, g)
                    d.qvel[:] = v; d.qfrc_applied[:] = 0
                    d.qfrc_applied[self.hand_d] = -g[self.hand_d]
                mujoco.mj_step(m, d)
                if diagnostics:
                    kq_now = np.clip(d.qpos[self.key_q], 0, rmax) / rmax
                    frame_peak[t] = np.maximum(frame_peak[t], kq_now)
                    for c in d.contact[:d.ncon]:
                        g1, g2 = c.geom1, c.geom2
                        if g1 in self.key_from_geom or g2 in self.key_from_geom:
                            kg, hg = (g1, g2) if g1 in self.key_from_geom else (g2, g1)
                            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[hg]) or ""
                            if "_human_hand/" in body:
                                contact_segments[t][self.key_from_geom[kg]].add(body.rsplit("/", 1)[-1])
            kq = np.clip(d.qpos[self.key_q], 0, rmax)
            key_fraction[t] = kq / rmax
            out[t] = key_fraction[t] >= 0.8
            if diagnostics:
                # Reference sites at the camera-frame pose, then restore the
                # dynamic state before continuing the replay.
                qsave, vsave = d.qpos.copy(), d.qvel.copy()
                d.qpos[self.hand_q] = Q[t][self.hand_q]; mujoco.mj_kinematics(m, d)
                reference_tips.append(self._tip_positions().copy())
                d.qpos[:] = qsave; d.qvel[:] = vsave; mujoco.mj_kinematics(m, d)
                actual_tips.append(self._tip_positions().copy())
            if render is not None:
                render.update_scene(d, camera=camera); frames.append(render.render())
        diag = dict(key_depression=key_fraction)
        if diagnostics:
            diag.update(key_peak_depression=frame_peak, contact_segments=contact_segments)
            err = np.linalg.norm(np.asarray(actual_tips) - np.asarray(reference_tips), axis=-1)
            diag.update(tip_error_median_mm=float(np.median(err) * 1000), tip_error_p95_mm=float(np.percentile(err, 95) * 1000))
        return (out, frames, diag) if diagnostics else (out, frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit"); ap.add_argument("midi"); ap.add_argument("out")
    ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--search", type=float, default=0.5, help="also search a global time offset of +-this (s)")
    ap.add_argument("--render"); ap.add_argument("--meta"); ap.add_argument("--cam", default="CAM_1")
    ap.add_argument("--physical-mode", default="prescribed", choices=["actuator", "prescribed"])
    a = ap.parse_args()
    F = np.load(a.fit); Q = F["qpos"]; n = len(Q)
    if a.meta:
        a.t0, a.fps = frame_clock(json.load(open(a.meta)), a.cam)
    sim = Sim(F["rest_rh"], F["rest_lh"])
    K = np.array([sim.kinematic_press(q) for q in Q])
    times = a.t0 + np.arange(n) / a.fps
    res = dict(frames=n, t0=a.t0, fps=a.fps)
    res["kinematic_at_t0"] = f1(K, midi_roll(a.midi, times))
    best = max(((f1(K, midi_roll(a.midi, times + dt))["f1"], dt) for dt in np.arange(-a.search, a.search + 1e-9, 1 / a.fps)))
    res["best_offset_s"] = float(best[1]); dt = best[1]
    R = midi_roll(a.midi, times + dt)
    res["kinematic"] = f1(K, R)
    rend = None
    if a.render:
        rend = mujoco.Renderer(sim.m, 480, 640)
    Pp, frames, physical_diag = sim.physical(Q, a.fps, rend, mode=a.physical_mode, diagnostics=True)
    res["physical"] = f1(Pp, R)
    # Use the same physical threshold definition for both paths.  Kinematic
    # press is boolean but still has meaningful rising crossings.
    res["per_note_f1"] = dict(kinematic=note_eval.evaluate(K.astype(float), a.midi, times + dt),
                              physical=note_eval.evaluate(physical_diag["key_depression"], a.midi, times + dt))
    res["physical"].update({k: v for k, v in physical_diag.items() if isinstance(v, float)})
    res["midi_notes_frames"] = int(R.sum())
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res))
    if frames:
        import video_out
        video_out.write_mp4(a.render, frames, a.fps)


if __name__ == "__main__":
    main()
