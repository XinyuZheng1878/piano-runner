"""One take as simulation data (no video): everything needed to put the person's hands into the MuJoCo piano scene.

sim_data.npz (frames at the camera rate, ~29.8 Hz, times on the MIDI clock):
  time (n,) s | qpos (n, nq) full MuJoCo state of the human-hand scene (both hands + 88 keys at rest)
  hand_qpos (n, 2, nj) joint angles [left, right] | joint_names (2, nj)
  tips (n, 2, 5, 3) fingertip positions in the piano frame, m [left, right] x [thumb..little]
  keypoints (n, 2, 21, 3) the 3D hand keypoints the pose was fitted to (MIDI-corrected), m
  keys_midi (n, 88) bool keys sounding in the recording | keys_sim (n, 88) key depression in the physics replay (0..1)
  rest_lh, rest_rh (21, 3) the player's hand shape (bone lengths) used to build the hand model
The Shadow-hand version of the same take (for the robot / FB) is shadow.npz in the same folder.
scene.xml (+ its mesh files): the MuJoCo scene; play.py: opens it (only needs pip install mujoco numpy).
"""
import glob, json, os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(__file__))
import replay as R


def export(out_dir, take_dir, cam):
    F = np.load(os.path.join(out_dir, "fit.npz")); T = np.load(os.path.join(out_dir, "tri.npz"))
    meta = json.load(open(os.path.join(take_dir, "meta.json"))); midi = glob.glob(os.path.join(take_dir, "*.mid"))[0]
    t0, fps = R.frame_clock(meta, cam); Q = F["qpos"]; n = len(Q); time = t0 + np.arange(n) / fps
    rep = json.load(open(os.path.join(out_dir, "replay.json"))) if os.path.exists(os.path.join(out_dir, "replay.json")) else {}
    time = time + rep.get("best_offset_s", 0.0)
    sim = R.Sim(F["rest_rh"], F["rest_lh"]); m, d = sim.m, sim.d
    names, adr = [[], []], [[], []]
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        for h, s in enumerate(("lh_", "rh_")):
            if nm.startswith(s + "human_hand/"):
                names[h].append(nm.split("/", 1)[1]); adr[h].append(m.jnt_qposadr[j])
    tips = np.zeros((n, 10, 3))
    for i in range(n):
        d.qpos[:] = Q[i]; mujoco.mj_kinematics(m, d); tips[i] = sim._tip_positions()
    _, _, diag = sim.physical(Q, fps, diagnostics=True)
    out = dict(time=time, qpos=Q.astype(np.float32), hand_qpos=np.stack([Q[:, adr[0]], Q[:, adr[1]]], 1).astype(np.float32),
               joint_names=np.array(names), tips=tips.reshape(n, 2, 5, 3).astype(np.float32), keypoints=T["X"].astype(np.float32),
               keys_midi=R.midi_roll(midi, time), keys_sim=diag["key_depression"].astype(np.float32),
               rest_lh=F["rest_lh"], rest_rh=F["rest_rh"], fps=np.float32(fps))
    np.savez_compressed(os.path.join(out_dir, "sim_data.npz"), **out)
    # the scene itself (piano + this player's hands) as plain MuJoCo XML, so the take opens without this code base
    import shutil, scene
    from dm_control import mjcf
    root, _ = scene.build(rest_rh=F["rest_rh"], rest_lh=F["rest_lh"])
    mjcf.export_with_assets(root, out_dir, "scene.xml")
    shutil.copy(os.path.join(os.path.dirname(__file__), "play.py"), out_dir)
    return out


if __name__ == "__main__":
    o = export(*sys.argv[1:4]); print({k: getattr(v, "shape", v) for k, v in o.items()})
