"""three-point semidefinite lower bound for the Coulomb energy of N points on the sphere (Cohn-Woo type), own primal-dual interior point + cutting planes.
find a_l>=0 (l>=1), F_k psd with  h(u)+h(v)+h(t) + [Fs(u,u,1)+Fs(v,v,1)+Fs(t,t,1)]/(N-2) + Fs(u,v,t) <= f(u)+f(v)+f(t)  for all inner products (u,v,t) of three different points; maximise the energy bound.
if the left side exceeds the right side by at most the factor 1+e everywhere, bound/(1+e) is valid.   python tp3b.py N dL d3 ROUNDS STEP(degrees, for the scan) [state file]
second version: rows for close points are never dropped, row limit, single precision matrix products early on (corrected by refinement with the exact operator), state saved every round"""
import sys,os,time; os.environ.setdefault('VECLIB_MAXIMUM_THREADS','4'); os.environ.setdefault('NUMBA_NUM_THREADS','4')
import numpy as np, numba as nb; from scipy.linalg import cho_factor,cho_solve,solve_triangular
R2=np.sqrt(2.)
def leg(k,d,u):
    u=np.asarray(u,float); s=np.sqrt(np.maximum(0,1-u*u)); p=np.ones_like(u)*np.sqrt(.5)
    for m in range(1,k+1): p=p*s*np.sqrt((2*m+1)/(2*m))
    out=[p]
    if d>k: out.append(u*np.sqrt(2*k+3)*p)
    for l in range(k+2,d+1): a=np.sqrt((4*l*l-1)/(l*l-k*k)); b=np.sqrt(((l-1)**2-k*k)/(4*(l-1)**2-1)); out.append(a*(u*out[-1]-b*out[-2]))
    return np.stack(out,1)
def P0(d,u):
    out=[np.ones_like(u),u]; [out.append(((2*l-1)*u*out[-1]-(l-1)*out[-2])/l) for l in range(2,d+1)]; return np.stack(out[:d+1],1)
f=lambda w:1/np.sqrt(np.maximum(2-2*w,1e-300))
class Md:
    def __init__(s,N,dL,d3):
        s.N,s.dL,s.d3=N,dL,d3; s.sz=[d3-k+1 for k in range(d3+1)]; s.tri=[np.triu_indices(m) for m in s.sz]; s.off=dL+1+np.cumsum([0]+[m*(m+1)//2 for m in s.sz]); s.n=s.off[-1]; one=leg(0,d3,np.array([1.]))[0]; s.one=one
        c=np.zeros(s.n); c[0]=N*N-N; c[1:dL+1]=-N; I,J=s.tri[0]; c[s.off[0]:s.off[1]]=-N/(3*(N-2))*one[I]*one[J]*np.where(I==J,1.,R2); s.c=c/2
        s.D=[]
        for m,(I,J) in zip(s.sz,s.tri): T=np.zeros((m*m,len(I))); w=np.where(I==J,1.,1/R2); T[I*m+J,np.arange(len(I))]=w; T[J*m+I,np.arange(len(I))]=w; s.D.append(T)
    def rows(s,W):
        W=np.asarray(W); M=len(W); A=np.zeros((M,s.n)); u,v,t=W.T; A[:,:s.dL+1]=P0(s.dL,u)+P0(s.dL,v)+P0(s.dL,t); tr=[]
        for a,b,c in ((u,v,t),(u,t,v),(v,t,u)):
            q=np.sqrt(np.maximum((1-a*a)*(1-b*b),1e-300)); tr.append((a,b,np.arccos(np.clip((c-a*b)/q,-1,1))))
        for k,(I,J) in enumerate(s.tri):
            w=np.where(I==J,1.,R2); S=slice(s.off[k],s.off[k+1])
            for x in (u,v,t):
                L=leg(k,s.d3,x); A[:,S]+=L[:,I]*L[:,J]*w/3/(s.N-2)
                if k==0: A[:,S]+=(s.one[I]*L[:,J]+s.one[J]*L[:,I])*w/3/(s.N-2)
            for a,b,ph in tr: La,Lb=leg(k,s.d3,a),leg(k,s.d3,b); A[:,S]+=np.cos(k*ph)[:,None]*(La[:,I]*Lb[:,J]+La[:,J]*Lb[:,I])*w/6
        r=f(u)+f(v)+f(t); return A/r[:,None]
    def mats(s,x):
        out=[]
        for k,m in enumerate(s.sz): I,J=s.tri[k]; a=x[s.off[k]:s.off[k+1]]*np.where(I==J,1.,1/R2); M=np.zeros((m,m)); M[I,J]=a; M[J,I]=a; out.append(M)
        return out
    def vec(s,Ms): return np.concatenate([M[I,J]*np.where(I==J,1.,R2) for M,(I,J) in zip(Ms,s.tri)])
def ipm(md,A,tol=1e-8,verbose=0,x0=None,itmax=90,f32=True):
    """max c x : A x + s = 1, s>=0, a>=0, F>=0"""
    M,n=A.shape; d=md.dL; c=md.c/md.N**2*2; o0=md.off[0]; t=1e-2
    if x0 is None: x=np.zeros(n); x[1:d+1]=t; F=[np.eye(m)*t for m in md.sz]; x[o0:]=md.vec(F)
    else: x=x0.copy()
    s=np.maximum(1-A@x,.1 if x0 is None else 1e-3); y=np.full(M,1./M); z=np.full(d,.1); Y=[np.eye(m)*.1 for m in md.sz]; nu=M+d+sum(md.sz); best=None
    if x0 is not None: mu0=1e-4; y=mu0/s/1; y*=min(1,1/y.sum()); z=mu0/np.maximum(x[1:d+1],1e-6); Y=[mu0*np.linalg.inv(Fk) for Fk in md.mats(x)]
    A32=A.astype(np.float32) if f32 else None; it=-1; nd=0
    while it<itmax-1:
        it+=1; F=md.mats(x); a=x[1:d+1]; mu=(s@y+a@z+sum((p*q).sum() for p,q in zip(F,Y)))/nu; rp=1-A@x-s; Z=np.zeros(n); Z[1:d+1]=z; Z[o0:]=md.vec(Y); rd=c+Z-A.T@y; pv=c@x; dv=y.sum()
        if verbose and it%verbose==0: print('   it',it,'primal %.6f dual %.6f'%(pv*md.N**2/2,dv*md.N**2/2),'mu %.1e rp %.1e rd %.1e'%(mu,abs(rp).max(),abs(rd).max()),flush=True)
        if abs(rp).max()<1e-9 and abs(rd).max()<1e-7 and mu*nu<tol*abs(dv): break
        Fi=[np.linalg.inv(p) for p in F]; Fi=[(p+p.T)/2 for p in Fi]; w2=y/s
        if f32: Aw=A32*np.sqrt(w2).astype(np.float32)[:,None]; S=(Aw.T@Aw).astype(float)
        else: Aw=A*np.sqrt(w2)[:,None]; S=Aw.T@Aw; nd+=1
        del Aw; i=np.arange(1,d+1); S[i,i]+=z/a; KB=[]
        for k in range(len(F)): K=(np.kron(Fi[k],Y[k])+np.kron(Y[k],Fi[k]))/2; KB.append(md.D[k].T@(K@md.D[k])); S[md.off[k]:md.off[k+1],md.off[k]:md.off[k+1]]+=KB[-1]
        dg=np.sqrt(np.diag(S)); S/=dg[:,None]; S/=dg; reg=1e-14
        fail=False
        while True:
            try: S[np.arange(n),np.arange(n)]=1+reg; C=cho_factor(S,lower=True,check_finite=False); break
            except np.linalg.LinAlgError:
                reg*=30
                if reg>(1e-9 if f32 else 1e-6):
                    if not f32: return x,y,F,it,'factor'
                    fail=True; break
        if fail: f32=False; A32=None; it-=1; continue
        bad=[0.]
        def op(v):
            o=A.T@(w2*(A@v)); o[1:d+1]+=z/a*v[1:d+1]
            for k in range(len(KB)): o[md.off[k]:md.off[k+1]]+=KB[k]@v[md.off[k]:md.off[k+1]]
            return o
        def solve(r):
            v=cho_solve(C,r/dg,check_finite=False)/dg; e0=np.abs(r/dg).max()
            for _ in range(8 if f32 else 3):
                res=r-op(v); e=np.abs(res/dg).max()/e0
                if e<1e-13: break
                v=v+cho_solve(C,res/dg,check_finite=False)/dg
            if f32: bad[0]=max(bad[0],np.abs((r-op(v))/dg).max()/e0)
            return v
        def step(mt,co=None):
            q=mt/s; g=mt/a; G=[mt*p for p in Fi]
            if co is not None:
                dx,ds,dy,da,dz,dF,dY=co; q=q-ds*dy/s; g=g-da*dz/a
                for k in range(len(G)): T=Fi[k]@dF[k]@dY[k]; G[k]=G[k]-(T+T.T)/2
            g_=np.zeros(n); g_[1:d+1]=g; g_[o0:]=md.vec(G); dx=solve(c+g_-A.T@(q-(y/s)*rp)); ds=rp-A@dx; dy=q-y-(y/s)*ds; da=dx[1:d+1]; dz=g-z-z/a*da; dF=md.mats(dx); dY=[]
            for k in range(len(F)): T=Fi[k]@dF[k]@Y[k]; dY.append(G[k]-Y[k]-(T+T.T)/2)
            return dx,ds,dy,da,dz,dF,dY
        ml=lambda v,e:min(1.,(-v[e<0]/e[e<0]).min()) if (e<0).any() else 1.
        def mm(X,E):
            L=np.linalg.cholesky(X); T=solve_triangular(L,E,lower=True); T=solve_triangular(L,T.T,lower=True); e=np.linalg.eigvalsh((T+T.T)/2)[0]; return min(1.,-1/e) if e<0 else 1.
        try:
            p=step(0.)
            if f32 and not bad[0]<1e-9: f32=False; A32=None; it-=1; continue
            ap=min([ml(s,p[1]),ml(a,p[3])]+[mm(u,v) for u,v in zip(F,p[5])]); ad=min([ml(y,p[2]),ml(z,p[4])]+[mm(u,v) for u,v in zip(Y,p[6])])
            m2=((s+ap*p[1])@(y+ad*p[2])+(a+ap*p[3])@(z+ad*p[4])+sum(((u+ap*du)*(v+ad*dv)).sum() for u,du,v,dv in zip(F,p[5],Y,p[6])))/nu; sg=min(1.,max(1e-3,(m2/mu)**3)); q=step(sg*mu,p)
            ap=min([ml(s,q[1]),ml(a,q[3])]+[mm(u,v) for u,v in zip(F,q[5])]); ad=min([ml(y,q[2]),ml(z,q[4])]+[mm(u,v) for u,v in zip(Y,q[6])])
        except np.linalg.LinAlgError: return x,y,md.mats(x),it,'numerics'
        fr=.95 if min(ap,ad)<.9 else .98; ap=min(1,fr*ap) if ap<1 else 1.; ad=min(1,fr*ad) if ad<1 else 1.
        if max(ap,ad)<1e-4: return x,y,md.mats(x),it,'stuck'
        x=x+ap*q[0]; s=s+ap*q[1]; y=y+ad*q[2]; z=z+ad*q[4]; Y=[u+ad*v for u,v in zip(Y,q[6])]
    return x,y,md.mats(x),it,'ok' if it<itmax-1 else 'itmax'
@nb.njit(parallel=True,fastmath=True)
def scan(x,G,h1,pen):
    n=len(x); K=G.shape[0]; T=np.full((n,n,n),np.float32(9.)); sn=np.sqrt(np.maximum(0.,1-x*x))
    for i_ in nb.prange(n):
        i=np.int64(i_)
        for j in range(i,n):
            p=x[i]*x[j]; rt=sn[i]*sn[j]+1e-12
            for l in range(j,n):
                if x[l]<p-rt: break
                if x[l]>p+rt: continue
                tot=0.
                for a,b,c in ((i,j,l),(j,l,i),(l,i,j)):
                    z=(x[c]-x[a]*x[b])/max(sn[a]*sn[b],1e-150); z=min(1.,max(-1.,z)); q0=1.; q1=z; t=G[0,a,b]+G[1,a,b]*z
                    for k in range(2,K): q2=2*z*q1-q0; q0=q1; q1=q2; t+=G[k,a,b]*q2
                    tot+=t/3
                T[i,j,l]=1-(h1[i]+h1[j]+h1[l]+tot)/(pen[i]+pen[j]+pen[l])
    return T
@nb.njit
def locmin(T,cut):
    n=T.shape[0]; out=[(0.,0,0,0)]
    for i in range(n):
        for j in range(i,n):
            for l in range(j,n):
                v=T[i,j,l]
                if v>=cut: continue
                ok=True
                for a in range(max(0,i-1),min(n,i+2)):
                    for b in range(max(0,j-1),min(n,j+2)):
                        for c in range(max(0,l-1),min(n,l+2)):
                            q=sorted((a,b,c))
                            if T[q[0],q[1],q[2]]<v: ok=False
                if ok: out.append((v,i,j,l))
    return out[1:]
class Ev:       # slack 1 - lhs/rhs at arbitrary triples
    def __init__(s,md,x): s.md=md; s.x=x; s.F=md.mats(x)
    def pair(s,u):
        md=s.md; r=P0(md.dL,u)@s.x[:md.dL+1]
        for k,F in enumerate(s.F):
            L=leg(k,md.d3,u); r+=((L@F)*L).sum(1)/3/(md.N-2)
            if k==0: r+=2*(L@F@md.one)/3/(md.N-2)
        return r
    def __call__(s,W):
        u,v,t=np.asarray(W).T; md=s.md; r=s.pair(u)+s.pair(v)+s.pair(t)
        for a,b,c in ((u,v,t),(u,t,v),(v,t,u)):
            q=np.sqrt(np.maximum((1-a*a)*(1-b*b),1e-300)); ph=np.arccos(np.clip((c-a*b)/q,-1,1))
            for k,F in enumerate(s.F): r+=np.cos(k*ph)*((leg(k,md.d3,a)@F)*leg(k,md.d3,b)).sum(1)/3
        return 1-r/(f(u)+f(v)+f(t))
    def grid(s,g,sh=0.):
        th=(np.arange(g)+.5+sh)*np.pi/g; y=np.r_[np.cos(th),-1.]; md=s.md; G=np.array([leg(k,md.d3,y)@F@leg(k,md.d3,y).T for k,F in enumerate(s.F)]); return y,scan(y,G,s.pair(y),f(y))
def dom(W): u,v,t=W.T; return 1+2*u*v*t-u*u-v*v-t*t
def near(h=2.5):          # triples with a small angle a: b over the whole range, c within the triangle inequality
    L=[(a,b,b+a*q) for a in np.r_[.3,1.:13.:1.] for b in np.arange(a,180+h/2,h) for q in (-1,-.5,0,.5,1)]; T=np.array(L); T=T[(T[:,1]<=180)&(T[:,2]>=T[:,0]*.999)]; T[:,2]=np.where(T[:,2]>180,360-T[:,2],T[:,2]); W=np.cos(np.radians(T)); return W[dom(W)>=-1e-12]
def tri(p): a,b,f_=p.T; return np.stack([np.cos(a),np.cos(b),np.clip(np.cos(a)*np.cos(b)+np.sin(a)*np.sin(b)*np.cos(f_),-1,1)],1)
def samp(h,amin,seed=0,fine=1.,coarse=1.):
    """triples of points as (side a, side b, angle between them) in radians, a<=b<=third side, about h degrees apart on the sphere, shifted at random"""
    g=np.random.default_rng(seed); out=[]; H=np.radians(h); H0=H; a0=np.radians(amin); A=[a0]; a=a0+g.random()*H*fine
    while a<2*np.pi/3: A.append(a); a+=H0*(fine if a<np.radians(36) else coarse)
    A.append(2*np.pi/3)
    for a in A:
        H=H0*(fine if a<np.radians(36) else coarse); B=np.r_[a,np.arange(a+g.random()*H,np.pi,H)]; B=B[B<=np.pi-a/2+1e-9]
        for b in B:
            d=H/max(np.sin(a),np.sin(b),.2); q=(np.cos(b)-np.cos(a)*np.cos(b))/max(np.sin(a)*np.sin(b),1e-12); lo=np.arccos(np.clip(q,-1,1)); P=np.pi-np.r_[0,np.arange(g.random()*d,np.pi-lo,d)]; P=np.r_[P[P>=lo-1e-9],lo]; out.append(np.stack([np.full(len(P),a),np.full(len(P),b),P],1))
    return np.vstack(out)
def slack(ev,p,m=40000): return np.concatenate([ev(tri(p[i:i+m])) for i in range(0,len(p),m)])
FINE=1.
def minima(ev,h,seed,cut):
    from scipy.spatial import cKDTree
    p=samp(h,.5,seed,FINE); v=slack(ev,p); k=np.where(v<cut)[0]; k=k[np.argsort(v[k])]; q=p[k]; E=np.stack([q[:,0],q[:,1],q[:,2]*np.maximum(np.maximum(np.sin(q[:,0]),np.sin(q[:,1])),.2)],1)
    if not len(k): return q,v[k],len(p),v.min()
    T=cKDTree(E); nb_=T.query(E,k=min(27,len(k)),distance_upper_bound=1.8*np.radians(h))[1]; nb_=np.where(nb_>=len(k),len(k),nb_).reshape(len(k),-1); rank=np.r_[np.arange(len(k)),len(k)]; ok=(rank[nb_].min(1)==np.arange(len(k))); return q[ok],v[k][ok],len(p),v.min()
def refine(ev,p,h,steps=9):
    val=slack(ev,p); st=np.array([(a,b,c) for a in(-1,0,1) for b in(-1,0,1) for c in(-1,0,1)]); H=np.full(len(p),np.radians(h)/2)
    for _ in range(steps):
        sc=1/np.maximum(np.maximum(np.sin(p[:,0]),np.sin(p[:,1])),.2); Q=p[:,None]+H[:,None,None]*st[None]*np.stack([np.ones_like(sc),np.ones_like(sc),sc],1)[:,None]; Q[...,:2]=np.clip(Q[...,:2],1e-3,np.pi); Q[...,2]=np.clip(Q[...,2],0,np.pi)
        v=slack(ev,Q.reshape(-1,3)).reshape(len(p),-1); k=v.argmin(1); i=np.arange(len(p)); b=v[i,k]; imp=b<val-1e-12; p=np.where(imp[:,None],Q[i,k],p); val=np.where(imp,b,val); H=np.where(imp,H,H/2.5)
    return p,val
def run(N,dL,d3,rounds,hs,E=None,warm=None):
    t0=time.time(); md=Md(N,dL,d3); n=md.n; NW=near(2.5 if N>100 else 4.5); h=8.
    while len(samp(h,12.,0,.8,1.15))<2.6*n: h*=.97
    IW=tri(samp(h,12.,0,.8,1.15)); cap=int(max((4. if n<8000 else 2.6)*n,1.5*(len(NW)+len(IW)))); W=np.vstack([NW,IW if warm is None else warm]); q=len(NW); A=md.rows(W); best=-1e99; TS=(1e-5,1e-5,3e-6,3e-6,1e-6,1e-6,3e-7); print('N',N,'dL',dL,'d3',d3,'unknowns',n,'rows',len(W),'of these near',q,'inner step %.2f'%h,'cap',cap,'%.0fs'%(time.time()-t0),flush=True); fn='work/tp3b_%d_%d_%d'%(N,dL,d3)
    XS=[]; tf=float(os.environ.get('TP3TOL','0'))
    for r in range(rounds):
        x,y,F,it,st=ipm(md,A,max(tf,TS[min(r,6)])); val=md.c@x; t1=time.time(); ev=Ev(md,x); P,vl,npt,ms=minima(ev,hs,r,2e-5); nl=len(P)
        if nl: P,vl=refine(ev,P[:4000],hs); ms=min(ms,vl.min())
        ok=val/(1+max(0,-ms)); np.savez(fn+'_last.npz',x=x,W=W,y=y,q=q,val=val,ms=ms)
        if ok>best: best=ok; np.savez(fn+'_best.npz',x=x,W=W,val=val,ok=ok,ms=ms)
        XS.append(x); np.savez(fn+'_all.npz',X=np.array(XS),val=[md.c@v for v in XS])
        qs=[int((vl<-e).sum()) for e in (1e-3,1e-4,1e-5)]
        print('round',r,st,'its',it,'rows',len(A),'relaxed %.6f'%val,'worst %.2e'%ms,'valid on grid %.6f'%ok,'' if E is None else 'gap %.3e'%((E-ok)/E),'samples',npt,'minima',nl,'below 1e-3/-4/-5',qs,'at',None if not nl else np.sort(np.degrees(np.arccos(tri(P[vl.argmin()][None])[0]))).round(1),'%.0fs (check %.0fs)'%(time.time()-t0,time.time()-t1),flush=True)
        if ms>-3e-7: break
        P=P[vl<1e-5]; J=[(0,0,0)]
        if len(P)<.05*cap: J+=[(1,0,0),(0,1,0),(0,0,1),(-1,0,0),(0,-1,0),(0,0,-1)]
        sc=1/np.maximum(np.maximum(np.sin(P[:,0]),np.sin(P[:,1])),.2); Q=P[:,None]+.4*np.radians(hs)*np.array(J)[None]*np.stack([np.ones_like(sc),np.ones_like(sc),sc],1)[:,None]; Q=Q.reshape(-1,3); Q[:,:2]=np.clip(Q[:,:2],1e-3,np.pi); Q[:,2]=np.clip(Q[:,2],0,np.pi); jit=tri(Q)
        sl=1-A@x; pr=np.where(y>1e-7,-1.,sl); pr[W.max(1)>np.cos(np.radians(13.))]=-1.5; pr[:q]=-2.; k=np.sort(np.argsort(pr,kind='stable')[:max(q,cap-len(jit))]); W=np.vstack([W[k],jit]); A=np.vstack([A[k],md.rows(jit)])
    return md,x,best
if __name__=='__main__':
    a=list(map(int,sys.argv[1:5]))+[float(sys.argv[5])]; EN={72:2255.001190975,200:18438.842717530406}; warm=None
    if len(sys.argv)>6: z=np.load(sys.argv[6]); warm=z['W'][int(z['q']) if 'q' in z else 0:]; print('starting from the rows of',os.path.basename(sys.argv[6]),flush=True)
    run(*a,E=EN.get(a[0]),warm=warm)
