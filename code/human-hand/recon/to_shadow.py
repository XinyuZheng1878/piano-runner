"""Human take (3D hand keypoints, piano frame) -> Shadow-hand joint poses in the seg_env scene, as an FB "human
expert" file (kinematic retargeting: per frame, the 26 joints of each Shadow hand are solved so its 5 fingertips sit
where the person's fingertips are; no physics, no actions).

Output npz (one per take), rows at 20 Hz, consecutive within an episode (layout = fb/piano_env.py FBView, without the
previous-action block):
  ep (N,)  obs (N, 223) = [q lh 26 | q rh 26 | dq*10 (52, 0 on an episode's first row) | keys 88 (MIDI 0/1) |
           sustain 1 (0) | fingertips 30 (task.hands order: rh th..lf, lh th..lf)]   ach (N, 88) uint8 (MIDI)
  plus tip_err (N, 2, 5) metres (Shadow tip - human tip; hand 0 = lh), times (N,) s on the MIDI clock.

usage: PYTHONPATH=omnipiano-setup:controller-baseline python human-hand/recon/to_shadow.py <tri.npz> <take_dir> <out.npz>
       [--cam CAM_1] [--seg 8] [--hz 20]
"""
import argparse, glob, json, os, sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(__file__))
import replay as R

TIPS = [4, 8, 12, 16, 20]          # th ff mf rf lf (MediaPipe order) = Shadow fingertip_sites order
W_AXIS = np.array([0.3, 1.0, 1.0])  # along the key (x) matters less than across keys (y) and height (z)


def shadow_scene():
    import seg_env as E
    from fb.piano_env import WEIGHTS, FBView
    root = os.path.join(os.path.dirname(__file__), "../../controller-baseline/out/clips.json")
    c = json.load(open(root))["clips"][0]
    env = E.make_seg_env([c], seed=0, weights=WEIGHTS, finger_ahead=True); env.reset()
    v = FBView(env); v.reset_view()
    return env, v


class ShadowIK:
    def __init__(self, physics, hand):
        self.ph = physics; self.m, self.d = physics.model.ptr, physics.data.ptr
        self.qadr = np.array(physics.bind(hand.joints).qposadr); self.dadr = np.array(physics.bind(hand.joints).dofadr)
        rng = np.array(physics.bind(hand.joints).range); self.lo, self.hi = rng[:, 0], rng[:, 1]
        self.sites = [physics.bind(s).element_id for s in hand.fingertip_sites]
        self.q0 = self.d.qpos[self.qadr].copy()

    def tips(self):
        return np.array([self.d.site_xpos[s] for s in self.sites])

    def solve(self, Y, iters=25, lam=3e-3):
        ok = np.isfinite(Y[:, 0])
        if ok.sum() == 0:
            return np.full(5, np.nan)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)); wv = np.tile(W_AXIS, ok.sum())
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            r = ((Y - self.tips())[ok]).ravel() * wv
            J = []
            for s, o in zip(self.sites, ok):
                if o:
                    mujoco.mj_jacSite(self.m, self.d, jp, jr, s); J.append(jp[:, self.dadr].copy())
            J = np.concatenate(J) * wv[:, None]
            # small pull to the neutral pose keeps unconstrained joints sensible
            A = J.T @ J + lam * np.eye(len(self.dadr)); b = J.T @ r + 1e-4 * (self.q0 - self.d.qpos[self.qadr])
            dq = np.linalg.solve(A, b)
            self.d.qpos[self.qadr] = np.clip(self.d.qpos[self.qadr] + dq, self.lo, self.hi)
            if np.abs(dq).max() < 1e-5:
                break
        mujoco.mj_kinematics(self.m, self.d)
        return np.where(ok, np.linalg.norm(self.tips() - Y, axis=-1), np.nan)


def resample(X, t_src, t_dst):
    """X (n, ...) sampled at t_src -> t_dst; NaN where either neighbour is NaN."""
    flat = X.reshape(len(X), -1); out = np.full((len(t_dst), flat.shape[1]), np.nan)
    i = np.clip(np.searchsorted(t_src, t_dst) - 1, 0, len(t_src) - 2); a = (t_dst - t_src[i]) / (t_src[i + 1] - t_src[i])
    out = flat[i] * (1 - a[:, None]) + flat[i + 1] * a[:, None]
    return out.reshape((len(t_dst),) + X.shape[1:])


def convert(tri_path, take, cam="CAM_1", seg=8.0, hz=20.0):
    X = np.load(tri_path)["X"]                                  # (n, 2, 21, 3) [left, right]
    if np.nanmean(X[:, 0, 0, 1]) > np.nanmean(X[:, 1, 0, 1]):  # the left hand must be on the bass side (-y)
        X = X[:, ::-1]
    meta = json.load(open(os.path.join(take, "meta.json"))); midi = glob.glob(os.path.join(take, "*.mid"))[0]
    t0, fps = R.frame_clock(meta, cam)
    ts = t0 + np.arange(len(X)) / fps
    tt = np.arange(ts[0], ts[-1], 1.0 / hz)
    tips = resample(X[:, :, TIPS], ts, tt)                      # (N, 2, 5, 3)
    ach = R.midi_roll(midi, tt).astype(np.uint8)
    env, v = shadow_scene(); ph = v.physics
    rh, lh = v.task.hands[0], v.task.hands[1]
    assert "rh" in rh.joints[0].full_identifier and "lh" in lh.joints[0].full_identifier
    iks = {0: ShadowIK(ph, lh), 1: ShadowIK(ph, rh)}
    N = len(tt); Q = np.zeros((N, 52)); T30 = np.zeros((N, 30)); err = np.full((N, 2, 5), np.nan)
    for i in range(N):
        for h in (0, 1):
            err[i, h] = iks[h].solve(tips[i, h], iters=80 if i == 0 else 25)
        Q[i] = np.concatenate([ph.data.qpos[iks[0].qadr], ph.data.qpos[iks[1].qadr]])
        T30[i] = np.concatenate([iks[1].tips().ravel(), iks[0].tips().ravel()])     # task.hands order: rh, lh
    ep = (np.arange(N) // int(round(seg * hz))).astype(np.int32)
    # a frame with no hand seen at all starts a new episode after it (no fake motion through gaps)
    seen = np.isfinite(tips[:, :, :, 0]).any(axis=(1, 2))
    ep = ep * 10000 + np.cumsum(~seen); keep = seen
    dq = np.zeros_like(Q); dq[1:] = Q[1:] - Q[:-1]
    first = np.r_[True, ep[1:] != ep[:-1]]; dq[first] = 0
    obs = np.concatenate([Q, dq * 10.0, ach.astype(np.float32), np.zeros((N, 1)), T30], 1).astype(np.float32)
    _, ep_ids = np.unique(ep[keep], return_inverse=True)
    out = dict(ep=ep_ids.astype(np.int32), obs=obs[keep], ach=ach[keep], tip_err=err[keep].astype(np.float32),
               times=tt[keep], q=Q[keep].astype(np.float32))
    return out, (env, v, iks)


def check(out, ctx, tol_y=0.004, tol_z=0.03):
    """Replay q in the Shadow scene: for every sounding (row, key), is some fingertip over that key and near its top?"""
    env, v, iks = ctx; ph = v.physics; piano = v.task.piano
    keys = [ph.bind(g) for g in piano._key_geoms]
    kxy = np.array([k.xpos[:2] for k in keys]); khalf = np.array([k.size[:2] for k in keys]); ktop = np.array([k.xpos[2] + k.size[2] for k in keys])
    hit = tot = 0
    for i in range(len(out["q"])):
        on = np.where(out["ach"][i])[0]
        if not len(on):
            continue
        ph.data.qpos[iks[0].qadr] = out["q"][i, :26]; ph.data.qpos[iks[1].qadr] = out["q"][i, 26:]
        mujoco.mj_kinematics(ph.model.ptr, ph.data.ptr)
        T = np.concatenate([iks[1].tips(), iks[0].tips()])
        assert np.allclose(T.ravel(), out["obs"][i, 193:223], atol=1e-4), "fingertip block does not match the replayed q"
        for k in on:
            near = (np.abs(T[:, 1] - kxy[k, 1]) <= khalf[k, 1] + tol_y) & (np.abs(T[:, 0] - kxy[k, 0]) <= khalf[k, 0] + 0.01) \
                   & (T[:, 2] <= ktop[k] + tol_z)
            hit += bool(near.any()); tot += 1
    return dict(sounding_key_frames=tot, fingertip_on_key_frac=hit / max(tot, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tri"); ap.add_argument("take"); ap.add_argument("out")
    ap.add_argument("--cam", default="CAM_1"); ap.add_argument("--seg", type=float, default=8.0); ap.add_argument("--hz", type=float, default=20.0)
    a = ap.parse_args()
    out, ctx = convert(a.tri, a.take, a.cam, a.seg, a.hz)
    np.savez_compressed(a.out, **out)
    rep = dict(rows=len(out["ep"]), episodes=int(out["ep"].max() + 1), tip_err_median_mm=float(np.nanmedian(out["tip_err"]) * 1000),
               **check(out, ctx))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
