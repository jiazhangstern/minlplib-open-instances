"""Lagrangian strip bound for the c16 lattice. python stripdual.py WIDTH STRIDE SECONDS THREADS"""
import sys,time,ctypes as ct,numpy as np; from concurrent.futures import ThreadPoolExecutor
L=ct.CDLL('work/strip.so'); L.solve.restype=ct.c_int; SC=2048
def ptr(a): return a.ctypes.data_as(ct.c_void_p)
class Dual:
    def __init__(s,C,V,H,w,st,thr):
        s.o=(C,V,H); s.w,s.st,s.R=w,st,C.shape[0]; s.n=len(st); s.thr=thr; W=C.shape[1]
        s.cc=np.array([sum(p<=c<p+w for p in st) for c in range(W)]); s.ch=np.array([sum(p<=c<p+w-1 for p in st) for c in range(W)]); assert s.cc.min()>0 and s.ch[:-1].min()>0
        s.th=[[ (C[:,p:p+w]/s.cc[p:p+w,None,None]).astype(float),(V[:,p:p+w]/s.cc[p:p+w,None]).astype(float),np.where((np.arange(w)<w-1)[None,:,None],H[:,p:p+w]/np.maximum(s.ch[p:p+w],1)[:,None],0.).astype(float)] for p in st]
        N=1<<(4*w); s.buf=[(np.empty(s.R*N,np.int32),np.empty(N,np.int32),np.empty(N,np.int32)) for _ in range(thr)]; s.pool=ThreadPoolExecutor(thr); s.free=list(range(thr))
    def ints(s):
        """integer split summing exactly to SC*original"""
        I=[[np.rint(a*SC).astype(np.int64) for a in t] for t in s.th]
        for k in range(3):
            tot=np.zeros_like(s.o[k]); 
            for p,t in zip(s.st,I): tot[:,p:p+s.w]+=t[k]
            d=SC*s.o[k]-tot; done=np.zeros(s.o[k].shape[1],bool)
            for p,t in zip(s.st,I):
                for c in range(s.w):
                    if k==2 and c==s.w-1: continue
                    if not done[p+c]: t[k][:,c]+=d[:,p+c]; done[p+c]=True
            tot[:]=0
            for p,t in zip(s.st,I): tot[:,p:p+s.w]+=t[k]
            assert (tot==SC*s.o[k]).all()
        return I
    def one(s,t):
        b=s.free.pop(); T,W0,W1=s.buf[b]; a=[np.ascontiguousarray(x,np.int32) for x in t]; v=np.empty((s.R,s.w,4),np.int8); h=np.empty((s.R,s.w,4),np.int8); e=L.solve(s.R,s.w,ptr(a[0]),ptr(a[1]),ptr(a[2]),ptr(v),ptr(h),ptr(T),ptr(W0),ptr(W1)); s.free.append(b); return e,v,h
    def solve(s): I=s.ints(); r=list(s.pool.map(s.one,I)); return sum(x[0] for x in r),r,I
    def grads(s,r):
        """edge products per strip minus their average"""
        G=[]; w=s.w
        for e,v,h in r:
            v=v.astype(float);h=h.astype(float); g0=v[:,:,:,None]*h[:,:,None,:]; g1=np.zeros_like(v); g1[:-1]=v[:-1]*v[1:]; g2=np.zeros_like(h); g2[:,:-1]=h[:,:-1]*h[:,1:]; G.append([g0,g1,g2])
        for k in range(3):
            tot=np.zeros(s.o[k].shape); cn=s.cc if k<2 else np.maximum(s.ch,1)
            for p,g in zip(s.st,G): tot[:,p:p+w]+=g[k]
            m=tot/cn.reshape((1,-1)+(1,)*(tot.ndim-2))
            for p,g in zip(s.st,G):
                g[k]-=m[:,p:p+w]; mask=(s.o[k][:,p:p+w]!=0); g[k]*=mask
                if k==2: g[k][:,w-1]=0
        return G
def run(D,target,tl,verb=True,every=20,log=''):
    t0=time.time(); best=-1e18; it=0; M=None; bestth=None; lam=1.; stall=0; hist=[]
    while time.time()-t0<tl:
        e,r,I=D.solve(); lb=e/SC; it+=1
        if lb>best+1e-6: 
            if lb>best+.05: stall=0
            best=lb; bestth=[[a.copy() for a in t] for t in D.th]
        else: stall+=1
        if best>target-2+1e-9: break            # energies are even: E>target-2 proves E>=target
        if stall>=25: lam*=.7; stall=0; D.th=[[a.copy() for a in t] for t in bestth]; M=None
        G=D.grads(r); nn=sum((g**2).sum() for t in G for g in t)
        if nn==0: print('consistent minimizers: strip bound is attained',lb); break
        if M is None: M=G
        else: M=[[.75*m+g for m,g in zip(a,b)] for a,b in zip(M,G)]
        nm=sum((g**2).sum() for t in M for g in t); dot=sum((g*m).sum() for a,b in zip(M,G) for g,m in zip(a,b)); step=lam*(target-lb)/max(nm,1e-9) if dot>0 else lam*(target-lb)/nn
        if dot<=0: M=G
        D.th=[[a+step*m for a,m in zip(t,g)] for t,g in zip(D.th,M)]
        if verb and it%every==0: print(log,'it',it,'lb %.3f best %.3f'%(lb,best),'target',target,'disagree %.0f'%nn,'lam %.2f'%lam,'%.0fs'%(time.time()-t0),flush=True)
    D.th=bestth or D.th; return best,it
if __name__=='__main__':
    w,sd,tl,thr=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); d=np.load('work/c16.npz'); st=list(range(0,16-w,sd))+[16-w]; D=Dual(d['C'],d['V'],d['H'],w,sorted(set(st)),thr); t=time.time(); e,_,_=D.solve(); print('strips',D.st,'first bound',e/SC,'%.2fs per evaluation'%(time.time()-t),flush=True); b,it=run(D,-14960,tl); print('BEST',w,sd,b,'iterations',it,'objective bound',float(d['const'])-b/20,flush=True); np.savez_compressed('work/c16_th_%d_%d.npz'%(w,sd),**{'%d_%d'%(i,k):a for i,t in enumerate(D.th) for k,a in enumerate(t)},st=np.array(D.st))
