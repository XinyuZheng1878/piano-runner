"""Watch a policy play live in the MuJoCo viewer: the simulation itself, in real time, camera under your mouse.

usage (macOS needs mjpython for the viewer window):
  MUJOCO_GL=glfw PYTHONPATH=omnipiano-setup envs/omni/bin/mjpython omnipiano-setup/live_play.py \
      [--policy sb3:<model.zip> | random] [--env <task id>] [--slow 1.0] [--loops 0]

Viewer: left-drag rotates, right-drag pans, scroll zooms, double-click selects a body, Space pauses,
Tab hides the side panels. Closing the window stops the program.
Key colours (only drawn, never part of the physics): blue = score wants it, not pressed;
green = pressed and wanted; red = pressed but not wanted. Top-left text shows time and running counts.
--slow 2 plays at half speed; --loops 0 repeats forever.
"""
import argparse, time
import numpy as np
import mujoco, mujoco.viewer
import omnipiano
import local_tasks
import record_dataset as RD

BLUE, GREEN, RED = (0.30, 0.55, 0.95, 1.0), (0.10, 0.75, 0.25, 1.0), (0.90, 0.20, 0.20, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="random"); p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--env", default="OmniPiano-TwinkleTwinkleLittleStar-TwoHand-GeneralRL-v0")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--slow", type=float, default=1.0, help="2 = half speed")
    p.add_argument("--loops", type=int, default=0, help="episodes to play, 0 = forever")
    a = p.parse_args()
    local_tasks.register_all()
    env = omnipiano.make(a.env, mode="eval", seed=a.seed)
    pol = RD.make_policy(a.policy, env, a.seed, a.noise)
    lay = RD.obs_layout(env)
    viewer, vm, vd, ep = None, None, None, 0
    try:
        while a.loops == 0 or ep < a.loops:
            obs, _ = env.reset(seed=a.seed + ep)
            dm = RD.inner_dm_env(env); ph, piano = dm.physics, dm.task.piano; dt = dm.control_timestep()
            if viewer is None:
                # The gym adapter rebuilds the simulation on every reset, and only one viewer can be open, so
                # the window shows its own copy of the model and the live state is mirrored into it each step.
                vm = ph.model.ptr; vd = mujoco.MjData(vm)
                viewer = mujoco.viewer.launch_passive(vm, vd)
                viewer.cam.lookat[:] = [0.0, 0.0, 0.05]; viewer.cam.distance = 0.9
                viewer.cam.azimuth = 180.0; viewer.cam.elevation = -65.0  # from the player's side, whole keyboard
            base = {k: ph.bind(piano.keys[k].geom[0]).rgba.copy() for k in range(88)}
            counts = np.zeros(3, int); done = False; t = 0.0; info = {}; nxt = time.perf_counter()
            while not done and viewer.is_running():
                want = np.asarray(obs, np.float32)[lay["goal"]][:88] > 0.5
                act = np.asarray(pol.predict(obs, deterministic=True), np.float32)
                with viewer.lock():
                    obs, r, term, trunc, info = env.step(act); done = bool(term or trunc)
                    on = np.asarray(piano.activation, bool)
                    for k in range(88):
                        col = GREEN if (on[k] and want[k]) else RED if on[k] else BLUE if want[k] else base[k]
                        ph.bind(piano.keys[k].geom[0]).rgba = col
                    src_m, src_d = ph.model.ptr, ph.data.ptr
                    vm.geom_rgba[:] = src_m.geom_rgba
                    vd.qpos[:] = src_d.qpos; vd.qvel[:] = src_d.qvel; vd.time = src_d.time
                    if vm.na: vd.act[:] = src_d.act
                    if vm.nmocap: vd.mocap_pos[:] = src_d.mocap_pos; vd.mocap_quat[:] = src_d.mocap_quat
                    mujoco.mj_forward(vm, vd)
                t += dt; counts += [(on & want).sum(), (on & ~want).sum(), (~on & want).sum()]
                if hasattr(viewer, "set_texts"):
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      f"{a.env.split('-')[1]}  episode {ep + 1}\nt = {t:5.2f} s\ncorrect / wrong / missed\nF1",
                                      f"{a.policy.split('/')[-1]}\n\n{counts[0]} / {counts[1]} / {counts[2]}\n"
                                      + (f"{info['episode_task/f1']:.3f}" if done and 'episode_task/f1' in info else "...")))
                viewer.sync()
                nxt += dt * a.slow; time.sleep(max(0.0, nxt - time.perf_counter()))
            if not viewer.is_running(): break
            print(f"episode {ep + 1}: F1 = {info.get('episode_task/f1', float('nan')):.3f}", flush=True)
            end = time.perf_counter() + 2.0
            while viewer.is_running() and time.perf_counter() < end: viewer.sync(); time.sleep(0.05)
            ep += 1
    finally:
        if viewer is not None: viewer.close()
        env.close()


if __name__ == "__main__":
    main()
