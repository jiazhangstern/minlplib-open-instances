"""paired test: pair.py TAG [mix1=1] KEY=VAL ...   closes the same sampled open nodes with the given settings"""
import sys,json; tag=sys.argv[1]; kw=dict(x.split('=') for x in sys.argv[2:]); av=sys.argv; import lzma,pickle,time,os; import tree_run; from sbb import *
F=pickle.load(lzma.open(kw.pop('front','run1/front_5.pkl.xz'))); F.sort(key=lambda z:z[0]); rng=np.random.default_rng(int(kw.pop('seed','11'))); K=int(kw.pop('n','12')); J=sorted(rng.choice(len(F),K,replace=False)); m1=int(kw.pop('mix1','0')); ep=float(kw.pop('EP','18')); AL=int(kw.pop('AL','0')); kinds=kw.pop('kinds','at'); TH=int(kw.pop('TH','1')); mx=float(kw.pop('tmax','150'))
OPT=dict(NC=8,LOOK=3,REL=2,ITL=200); OPT.update({k:int(v) for k,v in kw.items()}); P=build('a5',-27924.80); P=mixes(P,P['cap'],m1==1)
if m1:
    d=np.load('rowuse_a5.npz'); k0=len(d['U']); k=np.where(d['U']>=.005*d['n'])[0]; k=np.r_[k,np.arange(k0,P['M'].shape[0])]; P['M']=P['M'].tocsr()[k].tocsc(); P['M'].sort_indices(); P['rl']=P['rl'][k]; P['ru']=P['ru'][k]
else: P=slim(P,.005)
W=BB(P,kinds,**OPT); W.rule,W.ep,W.AL,W.TH='exp',ep,AL,TH; W.run(); W.B0=W.getb(); tree_run.W=W; tn=tt=0; R=[]
for j in J:
    i,o,nn,nl,dt,lo=tree_run.work((0,F[j][1],-27924.80,mx)); R.append((nn,round(dt,1))); tn+=nn; tt+=dt
print('%-8s nodes %d time %.0fs lps/node %.1f ms/node %.0f | %s'%(tag,tn,tt,W.nlp/tn,1e3*tt/tn,R),flush=True)
