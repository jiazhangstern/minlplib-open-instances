"""python ark_cg2.py half seconds : converge the convex relaxation (6*conv Pi) of one half; oracle = many local solves, numba coordinate/gradient"""
import sys; src=open('ark_cg.py').read().split("if __name__")[0]; exec(src); from numba import njit
h=int(sys.argv[1]); TL=float(sys.argv[2]); Hh=H[h]; e=Hh['e'].astype(np.int64); t=Hh['t']; rng=np.random.default_rng(h)
@njit(cache=True)
def loc(w,e,x,it):            # projected gradient with Barzilai-Borwein, then the value
    n=40; m=len(w); g=np.zeros(n); xo=x.copy(); go=np.zeros(n); st=2.; best=1e9; bx=x.copy()
    for k in range(it):
        g[:]=0.; v=0.
        for q in range(m):
            s=np.tanh(.5*(x[e[q,0]]+x[20+e[q,1]])); v+=w[q]*s; d=w[q]*.5*(1-s*s); g[e[q,0]]+=d; g[20+e[q,1]]+=d
        if v<best: best=v; bx[:]=x
        if k:
            a=0.;b=0.
            for i in range(n): dx=x[i]-xo[i]; dg=g[i]-go[i]; a+=dx*dx; b+=dx*dg
            if a<1e-22: break
            st=min(max(a/b,1e-2),1e3) if b>1e-16 else 1e3
        xo[:]=x; go[:]=g
        for i in range(n): lo=0. if i<20 else -1.; x[i]=min(max(x[i]-st*g[i],lo),lo+1)
    return best,bx
@njit(cache=True)
def many(w,e,X,it):
    v=np.zeros(len(X)); Y=X.copy()
    for k in range(len(X)): v[k],Y[k]=loc(w,e,X[k].copy(),it)
    return v,Y
cfun=lambda x:f(x[e[:,0]]+x[20+e[:,1]])
pts=[np.r_[tb[m[0]],tb[m[1]]] for m in Hh['maps']]; q_='runs/ark_s%d.npz'%h
import os
if os.path.exists(q_): pts+=list(np.load(q_)['pts'])
cols=[cfun(x) for x in pts]; t0=time.time(); best=-9; it=0; ub=((sum(cols)-t)**2).sum()
while time.time()-t0<TL:
    M=np.array(cols).T; m=M.shape[1]; st=clarabel.DefaultSettings(); st.verbose=False; st.tol_gap_abs=st.tol_gap_rel=1e-11
    r=clarabel.DefaultSolver(sp.triu(sp.csc_matrix(2*M.T@M+1e-13*np.eye(m)),format='csc'),-2*M.T@t,sp.csc_matrix(np.vstack([np.ones((1,m)),-np.eye(m)])),np.r_[6.,np.zeros(m)],[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(m)],st).solve(); lam=np.maximum(np.array(r.x),0); lam*=6/lam.sum(); y=M@lam; v=((y-t)**2).sum(); w=2*(y-t); base=(w@M).min(); it+=1
    S=[rng.uniform(0,1,(1500,40))-np.r_[np.zeros(20),np.ones(20)],(rng.random((1000,40))<.5)-np.r_[np.zeros(20),np.ones(20)]*1.,np.array([pts[i] for i in np.argsort(w@M)[:100]])]
    a,X=many(w,e,np.vstack(S),400); o=np.argsort(a); gap=6*(base-a[o[0]])
    if v-gap>best: best=v-gap; np.savez('runs/ark_v%d.npz'%h,w=w,y=y,v=v,lb=best,x=X[o[0]])
    np.savez('runs/ark_s%d.npz'%h,w=w,y=y,v=v,gap=gap,pts=np.array([pts[i] for i in np.where(lam>1e-9)[0]]))
    seen=set(); k_=0
    for i in o:
        if a[i]>=base-1e-9 or k_>=60: break
        if round(a[i],6) not in seen: seen.add(round(a[i],6)); cols.append(cfun(X[i])); pts.append(X[i]); k_+=1
    if m>1500: keep=np.where((lam>1e-7)|((w@M)<base+.02))[0]; q=list(keep)+list(range(m,len(cols))); cols=[cols[i] for i in q]; pts=[pts[i] for i in q]
    if it%10==1 or gap<1e-7: print(h,it,'mix %.6f'%v,'bound est %.6f'%best,'gap %.6f'%gap,'cols',m,'support',(lam>1e-3).sum(),'point %.6f'%ub,'%.0fs'%(time.time()-t0),flush=True)
    if gap<1e-7: break
print('support',np.round(np.sort(lam)[::-1][:20],3))
