"""tightening test: original-model plan (listed point and local variations re-optimised) must lie in the tightened box whenever lam is below its rate"""
from mplo import *; from ipo import *
nm='multiplants_stg1'; P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:-objective(P,x) if violation(P,x)<1e-5 else 9e9),float); I=Inst(nm); K=11; C=CFG[nm]; g=np.random.default_rng(int(sys.argv[1])); pat=[p for p in [r[3] for r in pickle.load(open('runs/op/%s_x.pkl'%nm,'rb')) if r[0]!='pruned']][0]; y0=C['y0']; nid=217
# rotation between the listed plan and the stored pattern
F_=data(nm); tr=F_[3]; FR,TO=F_[4],F_[5]; lp=[[None]*K for _ in range(2)]
for j in range(y0,P.n):
    if P.ub[j]<=1 and X[j]>.5:
        if j in tr: lp[tr[j][0]][tr[j][1]]=(FR[j][0]%3,TO[j][0]%3)
        elif j>=nid: s,r=divmod(j-nid,2*K); lp[r//K][r%K]=s
        else: u,r=divmod(j-y0,3*K); lp[u][r%K]=r//K
R=[r for r in range(K) if tuple(tuple(q[r:]+q[:r]) for q in lp)==pat]; assert len(R)==1; r0=R[0]
for j in range(y0,P.n):
    if P.ub[j]<=1: P.lb[j]=P.ub[j]=float(round(X[j]))
L=Loc(P,1e-9,2000,20.); out=0; N=0; mar=1e9; t=time.time(); lb0,ub0=list(P.lb),list(P.ub)
while time.time()-t<float(sys.argv[2]):
    # a random plan: fix the cycle time and one or two slot starts / the demand rate at perturbed values, optimise the rest
    q=g.choice([.003,.03,.15]); H=X[C['H']]*(1+q*g.normal()); fix={C['H']:float(np.clip(H,100,250))}
    if g.random()<.6: d=g.integers(3); fix[C['D']+d]=float(max(DM[d]*fix[C['H']],X[C['D']+d]*(1+q*g.normal())))
    x,o,v,_=L(X*(1+1e-3*g.normal(size=P.n)),fix)
    if v>1e-6 or o<100: continue
    lam=o*(1-g.choice([1e-6,1e-4,1e-3])); m=Pat3(I,pat,lam); dh=[r*.98 for r in m.RR]; D0=[max([I.tt[u][pat[u][k]] for u in range(2) if isinstance(pat[u][k],tuple)]+[0.]) for k in range(K)]
    b=(list(DM),dh,I.H0,I.H1,D0,[I.H1]*K,[[0.]*K for _ in range(3)],[[dh[p]*I.H1]*K for p in range(3)]); dl=np.diff(np.append(x[C['t0']:C['t0']+K],x[C['H']])); dl=np.roll(dl,-r0); inv=x[:33].reshape(3,11); H=x[C['H']]; d=x[C['D']:C['D']+3]/H; N+=1
    for r in range(3):
        b=m.tighten(b)
        if b is None: out+=1; print('LOST the plan completely',o,lam); break
        Fq=np.roll(inv,-r0-1,axis=1); s=min((d-b[0]).min()/50,(np.array(b[1])-d).min()/50,(H-b[2])/100,(b[3]-H)/100,(dl-b[4]).min()/10,(np.array(b[5])-dl).min()/10,(Fq-np.array(b[6])).min()/1e4,min((np.array(b[7])[p][k]-Fq[p][k])/1e4 for p in range(3) for k in range(K) if m.con[p][k] or m.con[p][(k+1)%K])); mar=min(mar,s); out+=s<-1e-6
print('plans',N,'outside a tightened box',out,'smallest scaled margin %.2e'%mar)
