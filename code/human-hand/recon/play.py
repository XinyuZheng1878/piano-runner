"""Open a take's sim_data.npz in the interactive MuJoCo viewer and play it (physics: hands drive the keys).
usage: python recon/play.py <folder with sim_data.npz> [--kinematic]   (needs a screen: run on a desktop, not the server)"""
import argparse, os, sys, time
import numpy as np
import mujoco, mujoco.viewer
sys.path.insert(0, os.path.dirname(__file__))
import replay as R

ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--kinematic", action="store_true"); a = ap.parse_args()
D = np.load(os.path.join(a.folder, "sim_data.npz")); Q = D["qpos"]; fps = float(D["fps"])
sim = R.Sim(D["rest_rh"], D["rest_lh"]); m, d = sim.m, sim.d
n_sub = max(1, int(round(1.0 / fps / m.opt.timestep)))
with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        mujoco.mj_resetData(m, d); d.qpos[sim.hand_q] = Q[0][sim.hand_q]; mujoco.mj_forward(m, d)
        for t in range(len(Q)):
            if not v.is_running():
                break
            t_start = time.time()
            if a.kinematic:
                d.qpos[:] = Q[t]; mujoco.mj_forward(m, d)
            else:
                d.ctrl[:] = Q[t][sim.act_q]
                for _ in range(n_sub):
                    mujoco.mj_step(m, d)
            v.sync(); time.sleep(max(0, 1 / fps - (time.time() - t_start)))
