"""repair(K,lo,hi,y,lam,Zs,xs): adjust the multipliers of the equality rows so that variables with a wide range have almost no leftover reduced cost.
The bound is always recomputed by check2, which is valid for ANY multipliers; the best one is returned."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, math
from pf2 import check2
def repair(K,lo,hi,y,lam,Zs,xs,rounds=8,log=False):
    eq=[k for k,(l,a,z) in enumerate(K.L) if a==z]; I=[];J=[];V=[]
    for q,k in enumerate(eq):
        for v,x in K.L[k][0].items(): I.append(q);J.append(v);V.append(x)
    A=sp.csr_matrix((V,(I,J)),shape=(len(eq),K.n)); lo=np.asarray(lo,float); hi=np.asarray(hi,float); x=np.where(np.isfinite(xs),xs,0.); x=np.minimum(np.maximum(x,lo),hi)
    quad={t[0] for t in K.obj if len(t)==2}; y=np.array(y,float); P={}; best=check2(K,lo,hi,y,lam,Zs,parts=P); by=y.copy(); hist=[best]; cur=y.copy()
    for rd in range(rounds):
        r=np.zeros(K.n); [r.__setitem__(v,p[0]) for v,p in P.items()]
        d=np.where(r>0,x-lo,hi-x); d=np.where(np.isfinite(d),d,1e6); wid=np.where(np.isfinite(hi-lo),hi-lo,1e6); d=np.maximum(d,1e-6*wid); d=np.minimum(d,1e7)
        for v in K.volt: d[v]=1e7
        for v in quad: d[v]=0.                 # a quadratic cost variable adapts by itself
        W=sp.diags(d**2); S=A@W@A.T; dg=S.diagonal(); S=S+sp.diags(1e-13*np.maximum(dg,1e-30)+1e-18*dg.max()); b=A@(d**2*r)
        try: F=sl.splu(S.tocsc()); D=F.solve(b); D+=F.solve(b-S@D)
        except Exception as e: hist.append(str(e)[:30]); break
        ok=False
        for st in (1.,.5,.1):
            c=cur.copy(); c[eq]+=st*D; P2={}
            try: lb=check2(K,lo,hi,c,lam,Zs,parts=P2)
            except AssertionError: continue
            if lb>best+1e-9*abs(best) or (st==1. and lb>best-1e-3*abs(best) and rd<3): 
                cur=c; P=P2; ok=True
                if lb>best: best=lb; by=c.copy()
                break
        hist.append(lb)
        if not ok: break
    if log: print('repair',[round(h,3) if not isinstance(h,str) else h for h in hist],flush=True)
    return best,by
