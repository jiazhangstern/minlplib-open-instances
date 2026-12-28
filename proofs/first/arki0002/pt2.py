"""python pt2.py half seconds seed : compiled version of pt.py. Annealing over sets of six pieces: exchange one or two pieces for columns of the relaxation that fit the rest, or perturb one piece, then local optimisation of all six"""
exec(open('ark_cg.py').read().split("if __name__")[0]); import sys,glob; from numba import njit
h=int(sys.argv[1]); TL=float(sys.argv[2]); seed=int(sys.argv[3]); e=H[h]['e'].astype(np.int64); t=H[h]['t']; i0,j0=e[:,0],20+e[:,1]
@njit(cache=True,fastmath=True)
def loc(x,i0,j0,t,it,tol):
    m=len(t); g=np.zeros((6,40)); xo=x.copy(); go=np.zeros((6,40)); S=np.zeros((6,m)); r=np.zeros(m); st=.05; best=1e9; bx=x.copy(); last=1e9; hist=np.full(8,1e9)
    for k in range(it):
        r[:]=-t
        for p in range(6):
            for q in range(m): s=np.tanh(.5*(x[p,i0[q]]+x[p,j0[q]])); S[p,q]=s; r[q]+=s
        v=0.
        for q in range(m): v+=r[q]*r[q]
        if v<best: best=v; bx[:]=x
        if k%50==49:
            if last-best<tol: break
            last=best
        g[:]=0.
        for p in range(6):
            for q in range(m): d=r[q]*(1-S[p,q]*S[p,q]); g[p,i0[q]]+=d; g[p,j0[q]]+=d
        if k:
            a=0.;b=0.
            for p in range(6):
                for i in range(40): dx=x[p,i]-xo[p,i]; dg=g[p,i]-go[p,i]; a+=dx*dx; b+=dx*dg
            if a<1e-20: break
            st=min(max(a/b,1e-3),20.) if b>1e-16 else 5.
        if v>3*best+1e-3: x[:]=bx; st=.02
        xo[:]=x; go[:]=g
        for p in range(6):
            for i in range(40): lo=0. if i<20 else -1.; x[p,i]=min(max(x[p,i]-st*g[p,i],lo),lo+1)
    return best,bx
@njit(cache=True)
def run(X,M,cum,starts,i0,j0,t,nit,seed,T0,T1,cur,cx,bv,bx):
    np.random.seed(seed); n=len(X); m=len(t); R=np.zeros(m); q=np.zeros(n)
    for it in range(nit):
        T=T0*(T1/T0)**(it/nit); x=cx.copy(); u=np.random.random()
        if u<.75:
            k=1 if u<.35 else 2; a=np.random.randint(6); b=(a+1+np.random.randint(5))%6; R[:]=t
            for p in range(6):
                if p!=a and (k==1 or p!=b):
                    for c in range(m): R[c]-=np.tanh(.5*(x[p,i0[c]]+x[p,j0[c]]))
            if k==2: z=min(np.searchsorted(cum,np.random.random()*cum[-1]),n-1) if np.random.random()<.5 else np.random.randint(n); x[b]=X[z]; R-=M[z]
            for z in range(n):
                s=0.
                for c in range(m): s+=(M[z,c]-R[c])**2
                q[z]=s
            o=np.argsort(q)[:30]; x[a]=X[o[int(30*np.random.random()**2)]]
        else:
            a=np.random.randint(6); w=np.random.random()
            for i in range(40):
                if np.random.random()<.3: lo=0. if i<20 else -1.; x[a,i]=lo+np.random.random() if w<.5 else 2*lo+1-x[a,i]
        v,y=loc(x,i0,j0,t,600,1e-5)
        if v<cur or np.random.random()<np.exp((cur-v)/T): cur=v; cx=y
        if v<bv+2e-4:
            v,y=loc(y,i0,j0,t,4000,1e-9)
            if v<bv: bv=v; bx=y.copy()
    return cur,cx,bv,bx
z=np.load('runs/pr%d.npz'%h); X=z['pts']; M=f(X[:,i0]+X[:,j0]); from cnt import master
v,lam=master(M.T,t,[]); cum=np.cumsum(lam); rng=np.random.default_rng(seed); t0=time.time(); G=9.; GX=None; c=0; NI=int(sys.argv[4]) if len(sys.argv)>4 else 3000
while time.time()-t0<TL:
    x=X[rng.choice(len(X),6,p=lam/lam.sum())].copy(); v,x=loc(x,i0,j0,t,600,1e-5); a=time.time(); c+=1; r=run(X,M,cum,X,i0,j0,t,NI,int(rng.integers(1<<30)),.004,.0003,v,x,v,x)
    if r[2]<G: G=r[2]; GX=r[3]; np.save('runs/pt%d_%d.npy'%(h,seed),GX.ravel())
    print(h,'run',c,'result %.8f'%r[2],'best %.8f'%G,'%.0fs'%(time.time()-a),flush=True)
