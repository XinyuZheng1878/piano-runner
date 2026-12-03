"""Play a take's simulation data in the interactive MuJoCo viewer. Needs only: pip install mujoco numpy
usage (in the take folder, which holds scene.xml + sim_data.npz):
    python play.py              (Mac: mjpython play.py)       physics: hands follow the recording, keys move by contact
    python play.py --kinematic  hands placed exactly at the recorded pose every frame
Needs a computer with a screen (not the server)."""
import argparse, os, time
import numpy as np
import mujoco, mujoco.viewer

ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--kinematic", action="store_true"); a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(os.path.join(a.folder, "scene.xml")); d = mujoco.MjData(m)
D = np.load(os.path.join(a.folder, "sim_data.npz")); Q = D["qpos"]; fps = float(D["fps"])
assert Q.shape[1] == m.nq, (Q.shape, m.nq)
hand_q = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if "human_hand/" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")])
hand_d = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if "human_hand/" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")])
act_q = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
n_sub = max(1, int(round(1.0 / fps / m.opt.timestep)))
with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        mujoco.mj_resetData(m, d); d.qpos[hand_q] = Q[0][hand_q]; mujoco.mj_forward(m, d)
        for t in range(len(Q)):
            if not v.is_running():
                break
            t0 = time.time()
            if a.kinematic:
                d.qpos[:] = Q[t]; mujoco.mj_forward(m, d)
            else:     # hands follow the recorded pose; keys move only when the hands push them
                q1 = Q[min(t + 1, len(Q) - 1)]
                for i in range(n_sub):
                    ref = Q[t] + (i + 1) / n_sub * (q1 - Q[t])
                    d.qpos[hand_q] = ref[hand_q]; d.qvel[hand_d] = 0; d.ctrl[:] = ref[act_q]
                    mujoco.mj_forward(m, d); mujoco.mj_step(m, d)
            v.sync(); time.sleep(max(0.0, 1.0 / fps - (time.time() - t0)))
