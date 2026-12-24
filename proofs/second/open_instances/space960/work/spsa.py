"""space960 annealing with stress and displacement limits. python spsa.py SEED SECONDS T0 T1 START.npy [lam0]"""
import os; os.environ['VECLIB_MAXIMUM_THREADS']='1'
import sys,time,ctypes as ct,numpy as np
L=ct.CDLL('work/spsa.so'); L.run.restype=ct.c_long; L.run.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5+[ct.c_long,ct.c_double,ct.c_double,ct.c_ulonglong,ct.c_void_p,ct.c_int]
d=np.load('work/sp.npz'); W,Q,F=d['W'],d['Q'],d['F']; n=960; m=len(F); N=n+m; seed=int(sys.argv[1]); tl=float(sys.argv[2]); T0,T1=float(sys.argv[3]),float(sys.argv[4]); a=np.load(sys.argv[5]).astype(np.int32); l0=float(sys.argv[6]) if len(sys.argv)>6 else 1.
lo=np.r_[np.full(n,-12.4999999),np.full(m,-14.999999)].astype(np.float32); hi=np.r_[np.full(n,24.999999),np.full(m,14.999999)].astype(np.float32)
def fac(a): K=Q@(a[:,None]*W); Ki=np.linalg.inv(K); R=Ki@Q; u=Ki@F; return np.vstack([W@R,R]),np.r_[W@u,u]
feas=lambda w:w[:n].max()<=25 and w[:n].min()>=-12.5 and abs(w[n:]).max()<=15
best=10**9; t0=time.time(); it=0; la=t0; Z,w=fac(a); print('start',a.sum(),w[:n].min(),w[:n].max(),abs(w[n:]).max(),feas(w),flush=True)
while time.time()-t0<tl:
    fr=(time.time()-t0)/tl; T=T0*(T1/T0)**fr; lam=l0*60**(fr**1.5); Zf=np.ascontiguousarray(Z.T,np.float32); wf=w.astype(np.float32); E=np.zeros(3); L.run(n,N,a.ctypes.data,Zf.ctypes.data,wf.ctypes.data,lo.ctypes.data,hi.ctypes.data,300000,T,lam,seed*1000003+it,E.ctypes.data,1500); it+=1; Z,w=fac(a)
    if feas(w) and a.sum()<best: best=int(a.sum()); np.save('work/sp_best_%d.npy'%seed,a)
    if time.time()-la>tl/8: la=time.time(); print('T %.3f lam %.2f sum %d pen %.3f best %s %.0fs'%(T,lam,a.sum(),E[1],best,la-t0),flush=True)
print('seed',seed,'best',best)
