"""python wn2rec.py T pickle : puts the schedule found on the reduced form back into the original model (binaries set, Ipopt on the rest), checks it there, saves runs/w2/wn2pt_T.npy"""
from wn2 import *; from wno import *; from ipo import Loc
T=int(sys.argv[1]); Z=pickle.load(open(sys.argv[2],'rb')); bst=next(z for z in Z if isinstance(z,tuple) and len(z)>=4 and isinstance(z[1],list)); f,cf,Lv,Q0,z=bst; P,w,D=data(T); R,eq,cs,big=split(P); lab={j:i for i,c in enumerate(cs) for j in c}; I=list(P.int); print('reduced form',f)
bal={1800.:[],720.:[],1600.:[]}
for k in range(P.m):
    J={j:float(c) for j,c in dict(P.J[k]).items() if c}
    for A in bal:
        if A in J.values() and -A in J.values(): bal[A].append(J)
hour={}
for t in range(T):
    for j,c in bal[1800.][t].items():
        if abs(c)==3600.: hour[lab[j]]=t
cls=[('A',I[:3*T]),('B',I[3*T:5*T]),('C',I[5*T:7*T]),('D',I[7*T:9*T])]; fix={}
for t in range(T):
    c1,c2,c3=cf[t]; n={'A':c1[0] if c1 else 0,'B':c2[0] if c2 else 0,'C':c2[1] if c2 else 0,'D':c3[0] if c3 else 0}
    for c,L in cls:
        q=[j for j in L if hour[lab[j]]==t]; assert len(q)==(3 if c=='A' else 2),(c,t,len(q))
        for i,j in enumerate(q): fix[j]=1. if i<n[c] else 0.
S=[np.array(solx(P,d),float) for d in readsol('waterno2_%02d'%T).values()]; S.sort(key=lambda x:objective(P,x) if violation(P,x)<1e-4 else 1e99); best=None
loc=Loc(P,1e-9,1500,60.); r=np.random.default_rng(0)
for tr in range(8):
    x=S[tr%min(len(S),4)].copy()
    for j,v in fix.items(): x[j]=v
    for A,l in ((1800.,0),(720.,1),(1600.,2)):
        for t in range(T):
            for j,c in bal[A][t].items():
                if c==A: x[j]=Lv[t+1][l]
                if c==-A: x[j]=Lv[t][l]
    if tr>=4: x=x+1e-2*r.normal(size=len(x))*(1-np.isin(np.arange(len(x)),I))
    lev={}
    for A,l in ((1800.,0),(720.,1),(1600.,2)):
        for t in range(T):
            for j,c in bal[A][t].items():
                if c==A: lev[j]=float(Lv[t+1][l])
                if c==-A: lev[j]=float(Lv[t][l])
    y1=loc(x,fix={**{j:min(max(v,P.lb[j]),P.ub[j]) for j,v in lev.items()},**fix}); print('  levels held: %.6f violation %.1e'%(y1[1],y1[2]))      # first with the tank levels held, then free
    y=loc(y1[0] if y1[2]<1e-2 else x,fix=fix); y=y[0] if isinstance(y,tuple) else y
    if y is None: print(tr,'none'); continue
    y=np.array(y,float); 
    for j in I: y[j]=round(y[j])
    o,v=objective(P,y),violation(P,y); print(tr,'model objective %.6f violation %.1e'%(o,v),flush=True)
    if v<1e-6 and (best is None or o<best[0]): best=(o,v,y)
    if best and best[0]<f+1e-4*abs(f)*.02: break
if best: np.save('runs/w2/wn2pt_%02d.npy'%T,best[2]); print('BEST',T,best[:2],'listed',objective(P,S[0]))
