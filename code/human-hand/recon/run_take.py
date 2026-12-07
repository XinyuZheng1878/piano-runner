"""One take end to end: 2D keypoints (per camera) -> 3D hands -> simulated hand poses -> replay vs MIDI.

usage: python recon/run_take.py <calib.json> <take_dir_with_meta_and_mid> <kp_dir> <out_dir> [--cams CAM_1 CAM_3 CAM_5] [--render]
kp_dir holds CAM_x.npz from vision/kp2d.py.  Camera frames are matched by their perf_ns clock in meta.json
(reference = first camera listed); takes without meta.json get their timing from sync.py.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import triangulate as T
import fit_hand as F
import replay as R
import midi_guide as MG


def run(calib_path, take_dir, kp_dir, out_dir, cams=None, render=False, ignore_meta=False):
    """Run one take and return the written reconstruction/replay summary.  Without meta.json (or with ignore_meta)
    the frame rate, camera offsets and MIDI clock are estimated from the data (sync.py)."""
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(take_dir, "meta.json"); meta = json.load(open(meta_path)) if os.path.exists(meta_path) else None
    calib = json.load(open(calib_path)); cams = cams or sorted(calib["cams"])
    kps = {c: dict(np.load(os.path.join(kp_dir, f"{c}.npz"))) for c in cams}
    midi = glob.glob(os.path.join(take_dir, "*.mid"))[0]
    import pretty_midi
    notes = [n for i in pretty_midi.PrettyMIDI(midi).instruments for n in i.notes]
    sync_diag = None
    if meta is not None and not ignore_meta:
        clocks = {c: R.frame_clock(meta, c) for c in cams}
        t_ref, fps = clocks[cams[0]]
        offsets = {c: int(round((t_ref - clocks[c][0]) * fps)) for c in cams}      # frame of cam c matching ref frame 0
        tri = T.run(calib, kps, offsets)
    else:
        import sync as SY
        if meta is not None and SY.wav_seconds(take_dir) is None:     # validation run on a take without its wav
            SY.fps_from_wav = lambda _d, _n, _f=R.frame_clock(meta, cams[0])[1]: _f
        t_ref, fps, offsets, sync_diag, tri = SY.estimate(calib, kps, cams, take_dir, notes)
        json.dump(dict(sync_diag, t0=t_ref, fps=fps, offsets=offsets), open(os.path.join(out_dir, "sync.json"), "w"), indent=1)
    ts = t_ref + np.arange(len(tri["X"])) / fps
    off, mg = MG.fit_offsets(tri["X"], ts, notes)
    tri["X_uncorrected"] = tri["X"]; tri["X_offset"] = MG.apply(tri["X"], off); tri["midi_offsets"] = off
    roll = R.midi_roll(midi, ts)
    tri["X"], moves, pressing = MG.refine(tri["X_offset"], roll, with_pressing=True); tri["midi_moves"] = moves; tri["pressing"] = pressing
    mv = np.linalg.norm(moves, axis=-1); mv = mv[mv > 0]
    mg["per_frame_move_mm_median"] = float(np.median(mv) * 1000) if len(mv) else 0.0
    mg["per_frame_move_mm_p90"] = float(np.percentile(mv, 90) * 1000) if len(mv) else 0.0
    np.savez_compressed(os.path.join(out_dir, "tri.npz"), **tri)
    json.dump(mg, open(os.path.join(out_dir, "midi_guide.json"), "w"), indent=1); print(json.dumps(mg))
    fit = F.fit(tri["X"], pressing=pressing)
    # no hand part may sit inside a key that is not sounding (physically impossible; it would play extra notes)
    import depenetrate as DP
    fit["qpos_raw"] = fit["qpos"]; sim = R.Sim(fit["rest_rh"], fit["rest_lh"])
    fit["qpos"], held = DP.hold_unseen(sim, fit["qpos"], tri["ok"]); mg["frames_held_unseen"] = held
    fit["qpos"], pen = DP.depenetrate(sim, fit["qpos"], roll, pressing=pressing)
    mg["frames_penetrating_silent_key_before"] = int((pen > 0.001).sum())
    np.savez_compressed(os.path.join(out_dir, "fit.npz"), **fit)
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "replay.py"), os.path.join(out_dir, "fit.npz"), midi,
           os.path.join(out_dir, "replay.json")]
    cmd += ["--meta", meta_path, "--cam", cams[0]] if sync_diag is None else ["--t0", str(t_ref), "--fps", str(fps)]
    if render:
        cmd += ["--render", os.path.join(out_dir, "sim.mp4")]
    subprocess.run(cmd, check=True)
    rep = json.load(open(os.path.join(out_dir, "replay.json")))
    summary = dict(frames=int(len(tri["X"])), offsets=offsets, ok_left=float(tri["ok"][:, 0].mean()), ok_right=float(tri["ok"][:, 1].mean()),
                   reproj_px_median=float(np.nanmedian(tri["err"])), ik_err_mm_median=float(np.nanmedian(fit["err"]) * 1000),
                   move_mm_median=mg["per_frame_move_mm_median"], move_mm_p90=mg["per_frame_move_mm_p90"], heldout_abs_dz_mm=mg["heldout_abs_dz_mm_after"], heldout_abs_dy_mm=mg["heldout_abs_dy_mm_after"], kinematic_f1=rep["kinematic"]["f1"], physical_f1=rep["physical"]["f1"], per_note_f1_kinematic=rep["per_note_f1"]["kinematic"]["f1"], per_note_f1_physical=rep["per_note_f1"]["physical"]["f1"], best_offset_s=rep["best_offset_s"], frames_held_unseen=mg["frames_held_unseen"], frames_penetrating_silent_key_before=mg["frames_penetrating_silent_key_before"], ik_restarts=fit["restarts"].tolist(), ik_finger_fixes=fit["finger_fixes"].tolist(), timing="meta.json" if sync_diag is None else "estimated", t0=t_ref, fps=fps)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1); print(json.dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib"); ap.add_argument("take"); ap.add_argument("kp"); ap.add_argument("out")
    ap.add_argument("--cams", nargs="+", default=None, help="default: the cameras in the calibration file"); ap.add_argument("--render", action="store_true")
    ap.add_argument("--ignore_meta", action="store_true", help="estimate timing from the data even if meta.json exists (validation)")
    a = ap.parse_args()
    run(a.calib, a.take, a.kp, a.out, a.cams, a.render, a.ignore_meta)


if __name__ == "__main__":
    main()
