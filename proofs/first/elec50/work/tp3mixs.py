"""best weighted average of the solutions of several rounds of tp3g.py; points come from the scan of tp3g.py (minima + refine), added until the average violates nothing found.  A sampled check only; the proof is tp3check.py.
python tp3mixs.py N dL d3 STEP LOOPS OUT.npz FIRSTROUND files_all.npz..."""
import sys,time; sys.path[:0]=['work','.']; import numpy as np, tp3g as T; from scipy.optimize import linprog
N,dL,d3=map(int,sys.argv[1:4]); hs=float(sys.argv[4]); loops=int(sys.argv[5]); out=sys.argv[6]; r0=int(sys.argv[7]); t0=time.time(); md=T.Md(N,dL,d3); X=np.vstack([np.load(f)['X'][r0:] for f in sys.argv[8:]]); K=len(X); val=X@md.c; EV=[T.Ev(md,x) for x in X]; print('solutions',K,val.round(4),flush=True); P=np.zeros((0,3)); S=np.zeros((0,K))
sc=lambda ev,seed: (lambda r: T.refine(ev,r[0][:7000],hs) if len(r[0]) else (r[0],r[1]))(T.minima(ev,hs,seed,2e-4))
def add(p):
    global P,S; P=np.vstack([P,p]); S=np.vstack([S,np.stack([T.slack(e,p) for e in EV],1)])
for i,e in enumerate(EV): p,v=sc(e,700+i); add(p[v<1e-5]); print('solution',i,'worst %.2e'%v.min(),'points',int((v<1e-5).sum()),flush=True)
q=0; best=None
for q in range(loops):
    # slack of the average = sum l_i S_i + (1-sum l_i): scaling below 1 is allowed
    r=linprog(-val/val.max(),A_ub=np.vstack([1-S,np.ones(K)]),b_ub=np.r_[np.full(len(S),1-2e-7),1.],bounds=(0,None),method='highs'); l=r.x; x=l@X; ms=0.; n=0; new=[]
    for s in range(3):
        p,v=sc(T.Ev(md,x),10*q+s); ms=min(ms,v.min()); n+=(v<-3e-7).sum(); new.append(p[v<1e-6])
    b=md.c@x; ok=b/(1+max(0,-ms)); print('loop',q,'weights',{int(i):round(float(w),3) for i,w in enumerate(l) if w>1e-4},'value %.5f'%b,'worst %.2e'%ms,'violated',n,'valid on grid %.5f'%ok,'%.0fs'%(time.time()-t0),flush=True)
    if best is None or ok>best: best=ok; np.savez(out,x=x,val=b,ms=ms)
    if ms>-1e-6: break
    add(np.vstack(new))
