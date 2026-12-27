"""Feasible patterns of one named pool: x>=0, sum x=1, y>=0, sum y<=cap, K<=x_i*y_t<=h.  With u=log x, v=log y the limits are linear and the capacity is convex, so this is a convex program:
cutting planes for sum exp(u)<=1 and sum exp(v)<=cap.  Heuristic help for the column generation only (no proof depends on it)."""
import numpy as np
from scipy.optimize import linprog
CACHE={}
def _solve(lk,lh,I,J,cap,c,dmin,nS,nT,start=None):          # max c.(u,v,delta); returns (delta,u,v) or None when infeasible
    n=nS+nT+1; A=[];b=[]
    for i in range(nS):
        for t in range(nT):
            r=np.zeros(n); r[i]=r[nS+t]=1.; r[-1]=1.; A.append(r); b.append(lh[i,t])
    for i,t in zip(I,J): r=np.zeros(n); r[i]=r[nS+t]=-1.; r[-1]=1.; A.append(r); b.append(-lk[i,t])
    def cut(z,o,m,rhs):          # sum exp(z)<=exp(rhs-delta), linearised at z (log-sum-exp is convex)
        f=np.log(np.exp(z-z.max()).sum())+z.max(); p=np.exp(z-f); r=np.zeros(n); r[o:o+m]=p; r[-1]=1.; A.append(r); b.append(rhs-f+p@z); return f
    for i in range(nS): r=np.zeros(n); r[i]=1.; r[-1]=1.; A.append(r); b.append(0.)
    for t in range(nT): r=np.zeros(n); r[nS+t]=1.; r[-1]=1.; A.append(r); b.append(np.log(cap))
    for k in range(60):
        r=linprog(-c,A_ub=np.array(A),b_ub=np.array(b),bounds=[(-30.,0.1)]*nS+[(-30.,6.)]*nT+[(dmin,.05)],method='highs-ds')
        if r.x is None: return None
        u,v,de=r.x[:nS],r.x[nS:nS+nT],r.x[-1]; e1=cut(u,0,nS,0.)+de; e2=cut(v,nS,nT,np.log(cap))-np.log(cap)+de
        if max(e1,e2)<1e-7: break
    return de,u,v
def patterns(h,K,cap,nr=5,seed=0):
    """(list of (x,y), margin): feasible patterns; empty list with a negative margin when there is none"""
    key=(h.tobytes(),K.tobytes())
    if key in CACHE: return CACHE[key]
    if len(CACHE)>4000: CACHE.clear()
    S=np.where((K>0).any(1))[0]; T=np.where((K>0).any(0))[0]; ix=np.ix_(S,T); k_,h_=K[ix],h[ix]; out=[]; de=-1.
    if (h_>0).all() and len(S):
        I,J=np.where(k_>0); lk=np.where(k_>0,np.log(np.maximum(k_,1e-300)),-99.); lh=np.log(h_); nS,nT=len(S),len(T); c=np.zeros(nS+nT+1); c[-1]=1.; r=_solve(lk,lh,I,J,cap,c,-5.,nS,nT); de=r[0] if r is not None else -9.
        def put(r):
            x=np.zeros(h.shape[0]); y=np.zeros(h.shape[1]); x[S]=np.exp(r[1]); y[T]=np.exp(r[2]); s=x.sum(); x/=s; y*=s
            if y.sum()<=cap*(1+1e-9) and (np.outer(x,y)>=K*(1-1e-8)).all() and (np.outer(x,y)<=h*(1+1e-8)).all(): out.append((x,y))
        if de>1e-9:
            put(r); rng=np.random.default_rng(seed)
            for z in range(nr):
                c=np.r_[rng.normal(size=nS+nT),0.]; q=_solve(lk,lh,I,J,cap,c,min(1e-6,.5*de),nS,nT)
                if q is not None: put(q)
    CACHE[key]=(out,de); return CACHE[key]
