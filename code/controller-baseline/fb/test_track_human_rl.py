import json, subprocess, sys
from pathlib import Path
import numpy as np
from fb.track_human_rl import HumanResidualEnv, gate_result, palm_local_tips, rollout
from fb.track_human import Mapper, Presser, play, f1
import seg_env as E
from fb.train_fb import human_clip
from fb.piano_env import FBView, WEIGHTS

TAKE=Path('/Users/zhengxinyu/Library/Application Support/Claude/scratch-workspaces/0642462e-2ceb-4eec-b57e-de2cbc95f62e/8ece7936-f58e-4eba-881e-ab6f98bb0ade/scratch-2026-11-25-820c2b/work/hd_shadow/shadow_202612020135.npz')
def test_score_matches_take():
 e=HumanResidualEnv(TAKE,0,.3,perturb=False); e.reset(); got=[]
 for t in range(e.T-1): got.append(e._policy_obs()[268:268+352].reshape(4,88)[0]); e.step(np.zeros(45))
 assert np.mean(np.asarray(got)==e.midi[1:]) == 1.; e.close()
def test_palm_invariant():
 e=HumanResidualEnv(TAKE,0,.3,perturb=False); e.reset(); q=e.qref[0].copy(); a=palm_local_tips(e.view,q)[0]; q[0]+=.01; q[25]-=.02; q[26]+=.01; assert np.max(np.abs(a-palm_local_tips(e.view,q)[0]))<1e-6; e.close()
def test_gate():
 b={'adj_wrong_rate':.2,'pen_rate':.05,'pen_max':.0022}
 assert gate_result(.8,.1,.05,b,.0022,.004)['passed']                  # penetration equal to press-IK is allowed
 assert not gate_result(.79,0,0,b)['passed']                           # F1
 assert not gate_result(.9,.11,0,b)['passed']                          # adjacent wrong presses not halved
 assert not gate_result(.9,0,.06,b,.002)['passed']                     # more frames > 1 mm than press-IK
 assert not gate_result(.9,0,.01,b,.003)['passed']                     # deeper than press-IK (median start)
 assert not gate_result(.9,0,.01,b,.002,.0051)['passed']               # one start deeper than 5 mm
 assert gate_result(.9,0,0,{'adj_wrong_rate':0})['passed']
 b2=dict(b,pen_max_all=.0062)                                          # press-IK's worst start deeper than 5 mm: cap follows it
 assert gate_result(.9,0,.01,b2,.002,.0060)['passed'] and not gate_result(.9,0,.01,b2,.002,.0063)['passed']
def test_zero_residual_matches_track_human():
 q, midi, raw = __import__('fb.track_human_rl',fromlist=['take_episode']).take_episode(TAKE,0)
 env=E.make_seg_env([human_clip(TAKE,0)],seed=0,weights=WEIGHTS,finger_ahead=True,lead=0,place_hands=False); full,_=env.reset(); v=FBView(env); v.reset_view(); pr=Presser(v); tips=raw[:,193:223].reshape(-1,2,5,3)[:,::-1]; pr.r_tip=float(np.median(tips[...,2])-pr.white_top)
 _,st=play(env,v,Mapper(v),q,midi,lead=1,tips=tips,pr=pr,ki=.5); env.close()
 class Z:
  def predict(self,o,deterministic=True): return np.zeros(45,np.float32),None
 assert abs(rollout(Z(),TAKE,0,.3,0,False,perturb=False)['f1']-f1(*st))<.02
def test_smoke(tmp_path):
 from fb.track_human_rl import main
 main(['--take',str(TAKE),'--ep','0','--out',str(tmp_path),'--smoke'])
 rows=list(__import__('csv').DictReader(open(tmp_path/'progress.csv')))
 assert rows and all(np.isfinite(float(x)) for r in rows for x in r.values())
