"""Attack on every closed node, independent of the box bounds: chkleaf.py DIR PART NPART [NSTART]
The limits of every named pool are rebuilt here from the node description alone (README, step 6) and compared with the ones the certificates use.
Then patterns w=x*y with a large value V are searched by alternating plain LPs (x for fixed y, y for fixed x; scipy).  Every pattern found is feasible, so its V is a true value; the count
D0+sum(1-V) with the best patterns must stay above 17.  A count at or below 17 would show that a certificate was wrong."""
import sys,json,numpy as np
from scipy.optimize import linprog
from prove3 import *
def limits(p,A,split,fl):
    L=[]; des=set().union(*A) if A else set()
    for j in range(len(A)):
        h=p.hi.copy(); K=np.zeros_like(h); xl,xu,yl,yu=np.zeros(p.a.nS),np.ones(p.a.nS),np.zeros(p.a.nT),np.full(p.a.nT,186.)
        for q in des: h[q]=p.hi[q] if q in A[j] else p.hi[q]/2
        for q in split: h[q]=min(h[q],p.lo[q]/2)
        for q in A[j]: K[q]=p.lo[q]/2
        for k,i,t,up,v in fl:
            if i<0:
                if k==j: (yl if up else yu)[t]=(max if up else min)((yl if up else yu)[t],v)
            elif t<0:
                if k==j: (xl if up else xu)[i]=(max if up else min)((xl if up else xu)[i],v)
            elif k==j:
                if up: K[i,t]=max(K[i,t],v)
                else: h[i,t]=min(h[i,t],v)
            elif up: h[i,t]=min(h[i,t],p.hi[i,t]-v)
        L.append((h,K,xl,xu,yl,yu))
    return L
def val(P,S1,B1,Ts,Tr,w): return float((P*w).sum()+(S1*np.minimum(1,w/B1)).sum()+(Ts*np.minimum(1,w.sum(0)/Tr)).sum())
def step(P,S1,B1,Ts,Tr,z,h,K,l,u,cap,eq):          # best v for w=z_a*v_b (v along the columns): LP with one variable per min-term
    A,T=P.shape; a1,b1=np.where((S1>0)&(z[:,None]>0)); t1=np.where(Ts>0)[0]; n=T+len(a1)+len(t1); c=np.zeros(n); c[:T]=(P*z[:,None]).sum(0); c[T:T+len(a1)]=S1[a1,b1]; c[T+len(a1):]=Ts[t1]
    with np.errstate(divide='ignore',invalid='ignore'): hi=np.minimum(u,np.where(z[:,None]>0,h/z[:,None],np.inf).min(0)); lo=np.maximum(l,np.where(K>0,K/z[:,None],0.).max(0))
    if (lo>hi*(1+1e-12)).any(): return None
    R=np.zeros((len(a1)+len(t1),n)); R[np.arange(len(a1)),T+np.arange(len(a1))]=1.; R[np.arange(len(a1)),b1]=-z[a1]/B1[a1,b1]; k=len(a1)+np.arange(len(t1)); R[k,T+k]=1.; R[k,t1]=-z.sum()/Tr[t1]
    s=np.r_[np.ones(T),np.zeros(n-T)]; r=linprog(-c,A_ub=np.vstack([R,s[None]]) if not eq else R if len(R) else None,b_ub=np.r_[np.zeros(len(R)),cap] if not eq else np.zeros(len(R)) if len(R) else None,A_eq=s[None] if eq else None,b_eq=[cap] if eq else None,bounds=[(a,max(a,b)) for a,b in zip(lo,hi)]+[(0,1)]*(n-T),method='highs')
    return np.clip(r.x[:T],lo,hi) if r.status==0 else None
def stepx(P,S1,B1,Ts,Tr,y,h,K,l,u):          # best shares x (sum 1) for fixed deliveries y
    S,T=P.shape; a1,b1=np.where((S1>0)&(y[None]>0)); n=S+len(a1); c=np.zeros(n); c[:S]=(P*y[None]).sum(1); c[S:]=S1[a1,b1]
    with np.errstate(divide='ignore',invalid='ignore'): hi=np.minimum(u,np.where(y[None]>0,h/y[None],np.inf).min(1)); lo=np.maximum(l,np.where(K>0,K/y[None],0.).max(1))
    if (lo>hi*(1+1e-12)).any(): return None
    R=np.zeros((len(a1),n)); R[np.arange(len(a1)),S+np.arange(len(a1))]=1.; R[np.arange(len(a1)),a1]=-y[b1]/B1[a1,b1]
    r=linprog(-c,A_ub=R if len(R) else None,b_ub=np.zeros(len(R)) if len(R) else None,A_eq=np.r_[np.ones(S),np.zeros(n-S)][None],b_eq=[1.],bounds=[(a,max(a,b)) for a,b in zip(lo,hi)]+[(0,1)]*(n-S),method='highs')
    return r.x[:S] if r.status==0 else None
if __name__=='__main__':
    D,part,np_=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); ns=int(sys.argv[4]) if len(sys.argv)>4 else 4; init(2.4,17,900000+part); p=G['p']; rng=np.random.default_rng(77+part); pool=G['pool']
    R=[json.loads(l) for l in open(D+'/nodes.jsonl')]; L=[r for r in R if r['status']=='closed'][part::np_]; done=skip=empty=nof=0; mx=0.; worst=(1e9,None); df=0.; t0=time.time()
    for r in L:
        A=[frozenset(map(tuple,a)) for a in r['node'][0]]; m=len(A)
        if m>17 or m<17: skip+=1; continue          # 18 named pools, or pools without a name (their class has no lower limits and is tested in chkrel.py)
        fl=[tuple(f) for f in (r['node'][2] if len(r['node'])>2 else [])]; lim=limits(p,A,[tuple(q) for q in r['node'][1]],fl); nd=dec(r['node']); C,_,_=caps(p,nd); X=extra(p,nd)
        for j,(h,K,xl,xu,yl,yu) in enumerate(lim):          # the limits of the certificates may add consequences of the others, never less room than these allow
            h2,K2=C[j]; e=X[j] or (np.zeros(p.a.nS),np.ones(p.a.nS),np.zeros(p.a.nT),np.full(p.a.nT,186.)); hc=np.minimum(np.minimum(h,yu[None]),xu[:,None]*186.); df=max(df,float((hc-h2).max()),float((K2-K).max()),float((xu-e[1]).max()),float((yu-e[3]).max()),float((e[0]-xl).max()),float((e[2]-yl).max()))
        d,D0=safe(p,nd,np.array(r['dual'])); P,S1,B1,Ts,_,_=prices(p,nd,d); V=np.full(m,-np.inf); st=[(a/a.sum(),b*a.sum()) for a,b in pool]
        for j,(h,K,xl,xu,yl,yu) in enumerate(lim):
            KK=np.where(K>0,K,1.); S2=np.where(K>0,bigof(P,S1,h,K,p.cap,1.),0.); gx=[x_[None] for x_,y_ in patterns(C[j][0],C[j][1],p.cap)[0]]; v_,XX,YY=pricex(P,S1,B1,S2,KK,C[j][0],p.cap,200,int(rng.integers(1<<30)),np.vstack([np.eye(p.a.nS)]+gx),25,Ts,p.Tr,X[j])          # starting shares only; feasibility and value are judged by the code of this file
            good=[k for k in np.argsort(-v_) if XX[k].sum()>.5 and okw(C[j][0],C[j][1],X[j],np.outer(XX[k],YY[k]))]; good=good[:2]+[good[k] for k in rng.permutation(len(good))[:max(ns-2,0)]] if good else []; nof+=not good
            for s in good:
                x=XX[s]/XX[s].sum(); last=-1e9
                for it in range(12):
                    y=step(P,S1,B1,Ts,p.Tr,x,h,K,yl,yu,186.,False)
                    if y is None: break
                    w=np.outer(x,y); v=val(P,S1,B1,Ts,p.Tr,w); ex_=(float((w-h).max()),float((K-w).max()),float(y.sum()-186.)); mx=max(mx,max(ex_)); lowok=max(ex_)<=1e-6
                    if not lowok: print('  not feasible, not counted: node',r['id'],'pool',j,'excess over h, below K, over the capacity',ex_,flush=True); break
                    V[j]=max(V[j],v)
                    if v<last+1e-7: break
                    last=v; x2=stepx(P,S1,B1,Ts,p.Tr,y,h,K,xl,xu)
                    if x2 is None: break
                    x=x2/x2.sum()
        if not np.isfinite(V).all(): empty+=1; continue          # no feasible pattern found for some pool: nothing to compare
        c=D0+(1-V).sum(); done+=1; worst=min(worst,(c,r['id']))
        if c<=17: print('WRONG: node',r['id'],'count with true patterns',c,flush=True)
        if done%25==0: print(done,'nodes attacked, smallest count %.5f (node %d), largest difference in the limits %.1e'%(worst+(df,)),'%.0fs'%(time.time()-t0),flush=True)
    print('END attacked',done,'| no pattern found for some pool',empty,'| not all 17 pools named',skip,'| smallest count %.6f at node %s'%worst,'| largest difference in the limits %.2e'%df,'| largest violation of a counted or refused pattern %.1e'%mx,'%.0fs'%(time.time()-t0))
