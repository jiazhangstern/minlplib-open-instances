"""As chkval4.py, with true solutions of the SIMPLIFIED network (17 equal pools, all arcs; chkrel.py EPS SEED NTEST [slow|rig]).
True solutions must survive.  For real solutions of the original problem with loss<=EPS (a target ABOVE the optimum): their pools satisfy every range, cut and class limit of the node they belong to (random branching pairs), the counting inequality holds for the LP's multipliers and for random ones, every pool's value is at most the guaranteed bound of its class, and certify() does not close the node.
Also with limits on single flows of named pools, drawn around the true value, and with up to all needed pairs assigned.
chkval4.py EPS SEED NTEST [slow]      slow: the certificate loop and box bounds of the second check"""
import glob
import sys
if len(sys.argv)>4 and sys.argv[4]=='rig':          # the rounding-safe certificate; claimed loss just below EPS
    import os; os.environ['RANGES']=sys.argv[1]; os.environ['CLAIM']='%.6f'%(float(sys.argv[1])-.001); from cert import *; import cert_rig,cert_slow; cert_slow.CAPR=1; certify=lambda p,nd,d,tl: (lambda r: (r[0],dict({'top':[0.]*18},**r[1])))(cert_rig.certify(p,nd,d,tl=tl))
elif len(sys.argv)>4: import cert,cert_slow; from cert import *; cert.PB=cert_slow.PB; cert_slow.CAPR=0
else: import cert3; from cert3 import *; cert3.COLS=False
eps,seed,nt=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng(seed); p=Prob(eps); g,a=p.g,p.a; C0=COV(g,p.R,eps,p.Tl); C0.solve(tl=60); pool=[(x,y) for w,x,y in C0.act]; S_=[]
from scipy.optimize import linprog
import scipy.sparse as sp
Ms=sp.csc_matrix(g.M); Pf=np.array([g.P[k] for k in range(g.nf)]); nS,nT=a.nS,a.nT
def strict(X):          # best flows for fixed mixes of the 17 equal pools (186 units, all arcs), no slack
    L=len(X); blk=[]; c=[]
    for l in range(L): E=sp.csr_matrix((X[l,Pf[:,0]],(np.arange(g.nf),Pf[:,1])),shape=(g.nf,nT)); blk.append(Ms[:,:g.nf]@E); c.append(g.c[:g.nf]@E)
    A=sp.vstack([sp.hstack(blk+[Ms[:,g.nf:]]),sp.hstack([sp.kron(sp.identity(L),np.ones((1,nT))),sp.csr_matrix((L,g.n-g.nf))])]).tocsc(); r=linprog(np.r_[np.concatenate(c),g.c[g.nf:]],A_ub=A,b_ub=np.r_[g.u,np.full(L,186.)],bounds=(0,None),method='highs-ds',options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    return None if r.x is None else (r.fun-LB,r.x[:L*nT].reshape(L,nT),r.x[L*nT:])
for f in sorted(glob.glob('sols/rx_*.npz')+glob.glob('sols/nlpr_*.npz')):
    d=np.load(f)
    if float(d['v'])>eps+.5: continue
    X=d['X'].copy(); X[X<1e-9]=0; X/=X.sum(1,keepdims=True); r=strict(X)
    if r is not None and r[0]<=eps-.005: S_.append((r[0],f,X,r[1],r[2]))
print('strict solutions of the simplified network',[(s[1],round(s[0],4)) for s in S_][:12],flush=True)
S_=[s for s in S_ if s[0]<=eps-.005]; print('eps',eps,'needed pairs',len(p.need),'true solutions',len(S_),'losses %.2f to %.2f'%(min(s[0] for s in S_),max(s[0] for s in S_)),flush=True); tot=0; mv=1e9; mg=1e9; refused=0
for k in range(nt):
    L,f,q,y,z=S_[int(rng.integers(len(S_)))]; assert min(q.min(),y.min())>-1e-7,'stored solution has a negative flow'; Q=np.maximum(q.T,0.); Y=np.maximum(y,0.); W=np.einsum('il,lt->lit',Q,Y);          # rounding noise below zero is cut off, otherwise the column filter refuses true pools
    T=W.sum(0)
    assert (T<=p.hi+1e-5).all() and (T>=p.lo-1e-5).all(),'range violated'
    des={}; split=set()          # the branching rule applied to the true solution
    for j in rng.permutation(len(p.need))[:int(rng.integers(0,len(p.need)+1)) if k%2 else int(rng.integers(0,25))]:
        i,t=p.need[j]; l=int(W[:,i,t].argmax())
        if W[l,i,t]>=p.lo[i,t]/2: des.setdefault(l,set()).add((i,t))
        else: split.add((i,t))
    ls=list(des); fl=[]
    for _ in range(int(rng.integers(0,12)) if ls else 0):          # limits on single flows
        j=int(rng.integers(len(ls))); w=W[ls[j]]; c_=np.argwhere((w>.05)&(p.hi>1e-6)) if rng.random()<.8 else np.argwhere(p.hi>1e-6)
        if not len(c_): continue
        i,t=c_[rng.integers(len(c_))]; b=float(w[i,t]*rng.choice([.7,.95,.999,1.001,1.05,1.5])+(.01 if w[i,t]<.01 else 0.))
        if 0<b<p.hi[i,t]: fl.append((j,int(i),int(t),int(w[i,t]>=b),b))
    for _ in range(int(rng.integers(0,8)) if ls else 0):          # limits on whole deliveries and on shares
        j=int(rng.integers(len(ls))); w=W[ls[j]]; f_=w.sum(0); s_=w.sum(1)/f_.sum(); u=rng.choice([.7,.95,.999,1.001,1.05,1.5])
        if rng.random()<.5: t=int(rng.choice(np.where(f_>.05)[0])) if rng.random()<.8 else int(rng.integers(len(f_))); b=float(f_[t]*u+(.01 if f_[t]<.01 else 0.)); 0<b<186 and fl.append((j,-1,t,int(f_[t]>=b),b))
        else: i=int(rng.choice(np.where(s_>.001)[0])) if rng.random()<.8 else int(rng.integers(len(s_))); b=float(s_[i]*u+(.001 if s_[i]<.001 else 0.)); 0<b<1 and fl.append((j,i,-1,int(s_[i]>=b),b))
    nd=Node([des[l] for l in ls],split,fl); Cl,B1,rhs=caps(p,nd); cls=[ls.index(l) if l in ls else len(ls) for l in range(17)]
    for l in range(17): h,K=Cl[cls[l]]; assert (W[l]<=h*(1+1e-6)+1e-5).all() and (W[l]>=K*(1-1e-6)-1e-5).all(),'class limit violated'
    for l in range(17):          # new limits: excess of the true pool over every limit
        ex=extra(p,nd)[cls[l]]
        if ex is None: continue
        f_=W[l].sum(0); s_=W[l].sum(1)/f_.sum(); e_=(float((ex[0]-s_).max()),float((s_-ex[1]).max()),float((ex[2]-f_).max()),float((f_-ex[3]).max())); assert max(e_)<=1e-7,('limit on shares or deliveries violated',l,e_)
    for qq in p.need: assert np.minimum(1,W[:,qq[0],qq[1]]/B1[qq]).sum()>=rhs[qq]-1e-5,'cut violated'
    for t,b in p.Tl.items(): assert np.minimum(1,W[:,:,t].sum(1)/p.Tr[t]).sum()>=p.Tk[t]-1e-5,'terminal cut violated'
    E_=extra(p,nd); assert all(okw(Cl[cls[l]][0]*(1+1e-6)+1e-6,Cl[cls[l]][1],None,W[l]) for l in range(17)),'a true pool is refused by the column filter'; v,act,inf=solve(p,nd,pool+[(Q[:,l],Y[l]) for l in range(17)],tl=6.,pert=(.1,1.)); d0=inf['dual']; m=len(ls); assert v<=17+1e-3,'LP value above 17 at a true solution'
    for r in range(4):
        d=d0*np.exp(rng.normal(0,.3*r,len(d0)))
        d2,D0=safe(p,nd,d); P,S1,B1_,Ts,Cl_,_=prices(p,nd,d2); V=[float((P*W[l]).sum()+(S1*np.minimum(1,W[l]/B1_)).sum()+(Ts*np.minimum(1,W[l].sum(0)/p.Tr)).sum()) for l in range(17)]; gapc=17-(D0+sum(1-x for x in V)); mv=min(mv,gapc); assert gapc>=-1e-5,'counting inequality violated %g'%gapc
        if r==0: V0=V
    ok,i_=certify(p,nd,d0,tl=12.); assert not ok,'a node with a true solution was closed!'; refused+=1; nfl=globals().get('nfl',0)+len(fl); top=i_['top']; mg=min(mg,min(top[cls[l]]-V0[l] for l in range(17))); assert mg>=-1e-6,'guaranteed bound below a true value'; tot+=1
    if k%5==4: print(tot,'tests passed (named pools in the last one %d, flow limits so far %d); closed wrongly 0; least slack of the counting inequality %.2e, of the pool bounds %.2e'%(len(ls),nfl,mv,mg),flush=True)
print('ALL PASSED',tot)
