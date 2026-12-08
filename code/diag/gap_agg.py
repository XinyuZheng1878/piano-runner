import json,glob,sys,numpy as np
pl=sys.argv[1] if len(sys.argv)>1 else 'plan'
d=[n for f in glob.glob(f'diag/out_gap/{pl}_*.json') for n in json.load(open(f))['notes']]
print(pl,len(d),'notes  hit in window %.0f%%'%(100*np.mean([n['hit'] for n in d])))
for k in 'PCAR':
    y=np.array([abs(n[k][0]) for n in d]); x=np.array([n[k][1] for n in d]); z=np.array([n[k][2] for n in d])
    off=np.array([abs(n[k][0])>n['half_w'] for n in d]); fr=np.array([n[k][1]>0 for n in d])
    print(k,'|dy| med %.1f p75 %.1f mm | off side %.0f%% | past front %.0f%% | dz med %.1f'%(np.median(y)*1e3,np.percentile(y,75)*1e3,off.mean()*100,fr.mean()*100,np.median(z)*1e3))
bad=lambda n,k: abs(n[k][0])>n['half_w'] or n[k][1]>0
for a,b,lab in (('P','C','speed limit'),('C','A','arm tracking'),('A','R','finger tracking/contact')):
    nb=sum(bad(n,b) and not bad(n,a) for n in d); fx=sum(bad(n,a) and not bad(n,b) for n in d)
    print('%-24s newly off-key %4.1f%%  fixed %4.1f%%'%(lab,100*nb/len(d),100*fx/len(d)))
on=[n for n in d if not bad(n,'R')]
print('over key at onset but not sounded: %.0f%% of those'%(100*np.mean([not n['hit'] for n in on])), ' their max depth med %.2f'%np.median([n['depth'] for n in on if not n['hit']]))
print('R off-key -> hit anyway %.0f%%'%(100*np.mean([n['hit'] for n in d if bad(n,'R')])))
