"""Residual SAC tracker for one Shadow-retargeted human piano take.

The policy never replaces the press IK: it only adds a bounded residual to its
45 canonical controls.  This makes a failed residual policy a useful, physical
press-IK baseline rather than a second open-loop retargeter.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import seg_env as E
from fb.train_fb import human_clip
from fb.piano_env import FBView, WEIGHTS, N_KEYS, LOOK, OBS_DIM
from fb.track_human import Mapper, Presser, set_pose, first_obs, window, f1

ACT_DIM = 45
# Reward weights, intentionally kept here so a saved run has one unambiguous objective.
KEY_W, TIP_W, JOINT_W, SMOOTH_W, PEN_W = 1.0, .3, .1, .05, .5
REPLAY_SAVE_EVERY = 500_000   # replay buffer is several GB: save it only this often (model.zip at every eval)


def _is_wrist(name):
    return "WRJ" in name


def _is_forearm(name):
    return "forearm" in name


def take_episode(path, ep):
    d = np.load(path); ix = np.where(d["ep"] == ep)[0]
    if len(ix) < 2:
        raise ValueError(f"episode {ep} has fewer than two frames")
    return d["q"][ix].astype(np.float64), (d["ach"][ix] > .5), d["obs"][ix]


def _palm_parts(view):
    """Return [lh,rh] palm and FF/LF knuckle body ids, without model-name assumptions."""
    m = view.physics.model.ptr
    import mujoco
    ans = []
    # q order is lh,rh while task hand order is rh,lh.
    for hand in (view.task.hands[1], view.task.hands[0]):
        names = [j.name.lower() for j in hand.joints]
        prefix = names[0].split("_")[0] if names else ""
        ids = []
        for suffix in ("palm", "ffknuckle", "lfknuckle"):
            hit = -1
            for i in range(m.nbody):
                n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                z = n.lower()
                if suffix in z and (not prefix or prefix in z): hit = i; break
            if hit < 0: # Shadow names can omit the hand prefix; constrain by unique suffix.
                hit = next(i for i in range(m.nbody) if suffix in ((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").lower()))
            ids.append(hit)
        ans.append(tuple(ids))
    return ans


def palm_local_tips(view, q=None):
    """Ten tips in their own palm frames, and the same positions in metres.

    If q is supplied this uses a scratch MjData only, so computing a reference
    cannot alter contacts or the live episode.
    """
    import mujoco
    ph = view.physics; m = ph.model.ptr
    d = ph.data.ptr if q is None else mujoco.MjData(m)
    if q is not None:
        d.qpos[:] = ph.data.qpos
        for hand, qq in zip((view.task.hands[1], view.task.hands[0]), (q[:26], q[26:])):
            d.qpos[np.asarray(ph.bind(hand.joints).qposadr)] = qq
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    out, metres = [], []
    for h, (palm, ff, lf) in enumerate(_palm_parts(view)):
        R, p = d.xmat[palm].reshape(3, 3), d.xpos[palm]
        width = np.linalg.norm(d.xpos[ff] - d.xpos[lf])
        sites = view.task.hands[1 - h].fingertip_sites # h=0 lh, task index 1
        xyz = np.array([d.site_xpos[ph.bind(s).element_id] for s in sites])
        local = (xyz - p) @ R / max(width, 1e-8)
        out.append(local); metres.append(xyz)
    return np.asarray(out, np.float32), np.asarray(metres, np.float64)


PEN_DEPTH = .001      # a frame "penetrates" when a hand geom is more than 1 mm inside a key
PEN_MAX_ABS = .005    # gate: no frame deeper than max(5 mm, press-IK's deepest start on the same starts)


def gate_result(f1_median, adj_wrong_rate, pen_rate, baseline, pen_max=0.0, pen_max_all=None):
    """pass = median F1 >= 0.80, adjacent wrong presses <= half of press-IK's, penetration no worse than press-IK on
    the same starts (fraction of frames > 1 mm and max depth, medians over starts), and no frame of any start deeper
    than max(5 mm, press-IK's deepest start) (pen_max_all = max depth over all starts)."""
    pen_max_all = pen_max if pen_max_all is None else pen_max_all
    base_adj = float(baseline["adj_wrong_rate"])
    base_pen, base_max = float(baseline.get("pen_rate", 0.0)), float(baseline.get("pen_max", 0.0))
    cap = max(PEN_MAX_ABS, float(baseline.get("pen_max_all", 0.0)))
    ok = (f1_median >= .80 and adj_wrong_rate <= .5 * base_adj and pen_rate <= base_pen and pen_max <= base_max
          and pen_max_all <= cap)
    return dict(pass_=bool(ok), passed=bool(ok), f1_median=float(f1_median), adj_wrong_rate=float(adj_wrong_rate),
                pen_rate=float(pen_rate), pen_max=float(pen_max), pen_max_all=float(pen_max_all), baseline_pen_rate=base_pen, baseline_pen_max=base_max,
                pen_max_abs=PEN_MAX_ABS, pen_max_cap=float(cap), baseline_adj_wrong_rate=base_adj,
                required_adj_wrong_rate=float(.5 * base_adj), baseline=baseline)


class HumanResidualEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, take, ep=0, resid=.3, seed=0, perturb=True):
        self.take, self.ep, self.resid, self.base_seed, self.perturb = str(take), int(ep), float(resid), int(seed), perturb
        self.qref, self.midi, self.raw = take_episode(take, ep); self.T = len(self.qref)
        self.clip = human_clip(take, ep)
        self.env = E.make_seg_env([self.clip], seed=seed, weights=WEIGHTS, finger_ahead=True, lead=0, place_hands=False)
        self.action_space = spaces.Box(-1, 1, (ACT_DIM,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM + 4*N_KEYS + 60 + ACT_DIM + 1,), np.float32)
        self.view = self.mp = self.pr = None
        self.rng = np.random.default_rng(seed)     # fresh perturbation every episode; reset(seed=s) restarts it

    def _contact_depth(self):
        """deepest hand-key penetration this frame (m, >= 0)."""
        ph = self.view.physics; m, d = ph.model.ptr, ph.data.ptr
        import mujoco
        deep = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            a = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            if c.dist < 0 and (("key" in a.lower() and "hand" in b.lower()) or ("key" in b.lower() and "hand" in a.lower())):
                deep = max(deep, -float(c.dist))
        return deep

    def _nominal(self):
        j = min(self.t + 1, self.T - 1)
        target = self.pr.solve(self.obs[:52].astype(np.float64), self.qref[j], *self.pr.targets(self.ref_tips[j], self.midi[j]))
        span = self.mp.hi - self.mp.lo
        self.integral = np.clip(self.integral + .5 * (self.mp.ctrl(target) - self.mp.ctrl(self.obs[:52])), -.3*span, .3*span)
        return self.mp.action(target, self.integral)

    def _policy_obs(self):
        refs = [palm_local_tips(self.view, self.qref[min(self.t + k, self.T-1)])[0].ravel() for k in (1,2)]
        score = np.zeros((4, N_KEYS), np.float32)
        for k in range(4):
            if self.t + 1 + k < self.T: score[k] = self.midi[self.t+1+k]
        return np.concatenate([self.obs, score.ravel(), refs[0], refs[1], self.nominal,
                               np.asarray([self.t / self.T])]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        full, _ = self.env.reset(); self.view = FBView(self.env); self.view.reset_view(); self.mp = Mapper(self.view); self.pr = Presser(self.view)
        tips = self.raw[:, 193:223].reshape(-1, 2, 5, 3)[:, ::-1]
        self.pr.r_tip = float(np.median(tips[...,2]) - self.pr.white_top); self.ref_tips = tips
        q0 = self.qref[0].copy()
        if self.perturb:
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            rng = self.rng
            # finger joints N(0, 0.05 rad), forearm slide +-1 cm; wrist (WRJ*) and forearm lift untouched
            for h, off in zip((self.view.task.hands[1], self.view.task.hands[0]), (0,26)):
                for i,j in enumerate(h.joints):
                    if "forearm_tx" in j.name: q0[off+i] += rng.uniform(-.01,.01)
                    elif not _is_wrist(j.name) and not _is_forearm(j.name): q0[off+i] += rng.normal(0,.05)
        set_pose(self.view, q0); self.obs = first_obs(self.view, q0); self.t = 0; self.integral = np.zeros(44); self.prev_action = np.zeros(ACT_DIM)
        self.nominal = self._nominal()
        return self._policy_obs(), {}

    def step(self, residual):
        obs_before, t_before = self.obs.copy(), self.t
        act = np.clip(self.nominal + np.clip(np.asarray(residual, np.float32), -1, 1)*self.resid, -1, 1)
        full, _, te, tr, _ = self.env.step(act); o2, ach, score = self.view(full)
        want = self.midi[min(self.t + 1, self.T-1)]
        on = ach > .5; tp, fp = int((on & want).sum()), int((on & ~want).sum())
        cur_local, cur_xyz = palm_local_tips(self.view); ref_local, ref_xyz = palm_local_tips(self.view, self.qref[min(self.t+1,self.T-1)])
        tip = float(np.exp(-np.sum((cur_xyz-ref_xyz)**2, axis=-1)/.02**2).mean())
        mask = np.ones(52, bool)
        for hand, off in zip((self.view.task.hands[1], self.view.task.hands[0]), (0,26)):
            for i,j in enumerate(hand.joints):
                if _is_wrist(j.name) or _is_forearm(j.name): mask[off+i] = False
        joint = float(np.exp(-np.abs(o2[:52][mask]-self.qref[min(self.t+1,self.T-1)][mask]).mean()/.2))
        depth = self._contact_depth(); pen = int(depth > PEN_DEPTH); reward = KEY_W*(tp-.5*fp)/max(int(want.sum()),1)+TIP_W*tip+JOINT_W*joint-SMOOTH_W*np.mean((act-self.prev_action)**2)-PEN_W*pen
        self.prev_action, self.obs, self.t = act, o2, self.t+1
        terminated = self.t >= self.T-1 or te; self.nominal = self._nominal() if not terminated else np.zeros(ACT_DIM)
        info = dict(tp=tp, fp=fp, fn=int((~on & want).sum()), ach=ach.astype(np.uint8), want=want.astype(np.uint8), pen=pen, depth=depth,
                    full_obs=o2, score=score, action=act, obs_before=obs_before, t_before=t_before)
        return self._policy_obs(), float(reward), bool(terminated), bool(tr), info

    def close(self): self.env.close()


def make_env(take, ep, resid, seed):
    def f(): return HumanResidualEnv(take, ep, resid, seed, True)
    return f


def rollout(model, take, ep, resid, seed, policy=True, record=False, perturb=True):
    env = HumanResidualEnv(take, ep, resid, seed, perturb); o,_ = env.reset(seed=seed); rows=[]; tp=fp=fn=active=wrong=adj=frames_pen=0; nframe=0; pen_max=0.0
    done=False
    while not done:
        a = model.predict(o, deterministic=True)[0] if policy else np.zeros(ACT_DIM, np.float32)
        no, _, term, trunc, z = env.step(a); on=z['ach'].astype(bool); want=z['want'].astype(bool)
        tp+=z['tp']; fp+=z['fp']; fn+=z['fn']; active+=int(on.sum()); wrong+=int((on&~want).sum()); adj += int((on & ~want & np.array([want[max(0,k-1):k+2].any() for k in range(N_KEYS)])).sum()); frames_pen += z['pen']; pen_max = max(pen_max, z['depth'])
        if record: rows.append((z['obs_before'],z['action'], no[:OBS_DIM],window(env.midi,z['t_before']),window(env.midi,z['t_before']+1),z['ach']))
        nframe += 1
        o= no; done=term or trunc
    env.close(); return dict(f1=f1(tp,fp,fn), wrong_rate=wrong/max(active,1), adj_wrong_rate=adj/max(active,1), pen_rate=frames_pen/max(nframe,1), pen_max=pen_max, rows=rows)


def evaluate(model, take, ep, resid, starts, out=None):
    base_path = Path(out)/"baseline.json" if out else None
    if base_path and base_path.exists(): baseline=json.loads(base_path.read_text())
    else:
        rs=[rollout(model,take,ep,resid,s,False) for s in starts]
        baseline={k:float(np.median([r[k] for r in rs])) for k in ('f1','wrong_rate','adj_wrong_rate','pen_rate','pen_max')}
        baseline['pen_max_all']=float(np.max([r['pen_max'] for r in rs]))
        if base_path: base_path.write_text(json.dumps(baseline,indent=1))
    rs=[rollout(model,take,ep,resid,s,True) for s in starts]
    vals={k:float(np.median([r[k] for r in rs])) for k in ('f1','wrong_rate','adj_wrong_rate','pen_rate')}
    vals['pen_max']=float(np.median([r['pen_max'] for r in rs])); vals['pen_max_all']=float(np.max([r['pen_max'] for r in rs]))
    vals['f1_min']=float(np.min([r['f1'] for r in rs]))
    return vals, baseline, gate_result(vals['f1'],vals['adj_wrong_rate'],vals['pen_rate'],baseline,vals['pen_max'],vals['pen_max_all'])


def _append(path,row):
    new=not path.exists()
    with open(path,'a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader() if new else None; w.writerow(row)

class EvalCallback:
    def __init__(self, out, take, ep, resid, every, starts): self.out=Path(out); self.take=take; self.ep=ep; self.resid=resid; self.every=every; self.starts=starts; self.t0=time.time(); self.next=0; self.next_replay=REPLAY_SAVE_EVERY
    def __call__(self):
        from stable_baselines3.common.callbacks import BaseCallback
        outer=self
        class C(BaseCallback):
            def _on_step(self):
                if self.num_timesteps < outer.next: return True
                outer.next=((self.num_timesteps//outer.every)+1)*outer.every
                v,b,g=evaluate(self.model,outer.take,outer.ep,outer.resid,outer.starts,outer.out); g['pass']=g.pop('passed'); (outer.out/'gate.json').write_text(json.dumps(g,indent=1))
                row=dict(steps=self.num_timesteps,minutes=round((time.time()-outer.t0)/60,3),f1_median=v['f1'],f1_min=v['f1_min'],wrong_rate=v['wrong_rate'],adj_wrong_rate=v['adj_wrong_rate'],pen_rate=v['pen_rate'],pen_max=v['pen_max'],pen_max_all=v['pen_max_all'],**{'baseline_'+k:x for k,x in b.items()}); _append(outer.out/'progress.csv',row)
                self.model.save(outer.out/'model.zip')
                if self.num_timesteps >= outer.next_replay:
                    self.model.save_replay_buffer(outer.out/'replay.pkl'); outer.next_replay = self.num_timesteps + REPLAY_SAVE_EVERY
                return True
        return C()


def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--take',required=True); p.add_argument('--ep',type=int,required=True); p.add_argument('--out',required=True); p.add_argument('--steps',type=int,default=3000000); p.add_argument('--envs',type=int,default=14); p.add_argument('--torch-threads',type=int,default=3); p.add_argument('--resid',type=float,default=.3); p.add_argument('--seed',type=int,default=0); p.add_argument('--eval-every',type=int,default=50000); p.add_argument('--n-starts',type=int,default=10); p.add_argument('--smoke',action='store_true'); p.add_argument('--save-expert',action='store_true'); a=p.parse_args(argv)
    if a.smoke: a.steps,a.envs,a.n_starts,a.eval_every=2000,2,2,1000
    import torch; torch.set_num_threads(a.torch_threads)
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); starts=list(range(1000,1000+a.n_starts))
    v=(SubprocVecEnv if a.envs>1 else DummyVecEnv)([make_env(a.take,a.ep,a.resid,a.seed+i) for i in range(a.envs)])
    ck=out/'model.zip'
    if ck.exists(): model=SAC.load(ck,env=v,device='cpu'); (model.load_replay_buffer(out/'replay.pkl') if (out/'replay.pkl').exists() else None)
    else: model=SAC('MlpPolicy',v,gamma=.8,batch_size=256,buffer_size=1_000_000,learning_starts=5000,learning_rate=3e-4,train_freq=1,gradient_steps=-1,policy_kwargs=dict(net_arch=[256,256,256]),seed=a.seed,device='cpu',verbose=0)
    vals, base, g0 = evaluate(model,a.take,a.ep,a.resid,starts,out)
    g0['pass'] = g0.pop('passed'); (out/'gate.json').write_text(json.dumps(g0,indent=1))
    _append(out/'progress.csv',dict(steps=model.num_timesteps,minutes=0.0,f1_median=vals['f1'],f1_min=vals['f1_min'],wrong_rate=vals['wrong_rate'],adj_wrong_rate=vals['adj_wrong_rate'],pen_rate=vals['pen_rate'],pen_max=vals['pen_max'],pen_max_all=vals['pen_max_all'],**{'baseline_'+k:x for k,x in base.items()}))
    cb=EvalCallback(out,a.take,a.ep,a.resid,a.eval_every,starts)(); model.learn(total_timesteps=max(0,a.steps-model.num_timesteps),callback=cb,reset_num_timesteps=False)
    v.close(); vals,base,g=evaluate(model,a.take,a.ep,a.resid,starts,out); g['pass']=g.pop('passed'); (out/'gate.json').write_text(json.dumps(g,indent=1)); model.save(out/'model.zip'); model.save_replay_buffer(out/'replay.pkl')
    if a.save_expert or g['pass']:
        rr=[rollout(model,a.take,a.ep,a.resid,s,True,True) for s in starts]; rows=[x for r in rr for x in r['rows']]
        if rows:
            obs,act,nobs,score,nscore,ach=map(np.asarray,zip(*rows))
            np.savez_compressed(out/'expert.npz',obs=obs.astype(np.float32),act=act.astype(np.float32),next_obs=nobs.astype(np.float32),score=score.astype(np.uint8),next_score=nscore.astype(np.uint8),ach=ach.astype(np.uint8),ep=np.repeat(np.arange(len(rr),dtype=np.int32),[len(r['rows']) for r in rr]),f1=np.asarray([r['f1'] for r in rr]),gate=json.dumps(g))

if __name__ == '__main__': main()
