"""storage functions for the glider model with fixed step h: polynomials W_n(s), total degree DEG (Chebyshev basis), own primal-dual LP solver with cutting planes
 step n=1..N-1:  W_{n-1}(s') - W_n(s) >= h(vx+lam vy)/SC   for all (v,c) with |s|,|s'|<=RAD, s=A+(2/h)v, s'=(2/h)v-A (and y_1>=0 in step 1)
 bound = [h vx0 + lam(h vy0+100)]/SC + max_c0 W_0(s_0) - min_cN W_{N-1}(s'_N)
 ip.py N h DEG SECONDS OUT [WARM]"""
import sys,time,os,pickle; import numpy as np; from numba import njit,prange; from scipy.linalg import solve_triangular; from concurrent.futures import ThreadPoolExecutor
g=9.81; CD0,CD2,CL=.0026894,.0055102642,.0791; VF=np.array([13.23,-1.288]); W0=2.5*(1-6.25)*np.exp(-6.25); SC=1000.; RAD=10.15; RR=float(os.environ.get('RR',1e-5)); NCOR=int(os.environ.get('NCOR',4)); RMIN=float(os.environ.get('RMIN',1e-9)); SS=10.2
@njit(cache=True)
def acc(u,e,c):
    r=np.sqrt(u*u+e*e); D=CD0+CD2*c*c; return -CL*c*r*e-D*r*u,CL*c*r*u-D*r*e-g
@njit(cache=True)
def pev(C,deg,x,y):     # sum_{i+j<=deg} C[k] T_i(x) T_j(y)
    s=0.; k=0; a0=1.; a1=x
    for i in range(deg+1):
        b0=1.; b1=y; t=0.
        for j in range(deg+1-i): t+=C[k]*b0; b0,b1=b1,2*y*b1-b0; k+=1
        s+=t*a0; a0,a1=a1,2*x*a1-a0
    return s
def mono(deg,x,y):
    T=lambda x:np.cos(np.arange(deg+1)[:,None]*np.arccos(np.clip(x,-1,1))); a,b=T(np.atleast_1d(x)),T(np.atleast_1d(y)); return np.stack([a[i]*b[j] for i in range(deg+1) for j in range(deg+1-i)],-1)
@njit(cache=True)
def vel(px,py,c,h):      # the unique v with (2/h)v-A(v,c)=(px,py)
    rx,ry=px,py-g; R=np.sqrt(rx*rx+ry*ry)
    if R<1e-12: return 0.,0.
    D=CD0+CD2*c*c; L=CL*c; q=2/h; a=D*D+L*L; x=min(R/q,np.sqrt(R/np.sqrt(a)))      # a x^4+2Dq x^3+q^2 x^2=R^2, convex increasing, start right of the root
    for _ in range(60):
        f=((a*x+2*D*q)*x+q*q)*x*x-R*R; d=((4*a*x+6*D*q)*x+2*q*q)*x; y=x-f/d
        if not y<x-1e-15*x: break
        x=y
    t=D*x*x+q*x; l=L*x*x; co=t/R; si=l/R; return x*(rx*co-ry*si)/R,x*(ry*co+rx*si)/R
@njit(cache=True)
def gn(C0,C1,deg,h,lam,px,py,c,vm):      # node function in the coordinates (s',c)
    if px*px+py*py>RAD*RAD: return -1e9
    u,e=vel(px,py,c,h); sx,sy=4/h*u-px,4/h*e-py
    if u<0 or e<vm or sx*sx+sy*sy>RAD*RAD: return -1e9
    return h*(u+lam*e)/SC+pev(C1,deg,sx/SS,sy/SS)-pev(C0,deg,px/SS,py/SS)
@njit(cache=True)
def s0c(c,h):
    a,b=acc(13.23,-1.288-2.5*(1-6.25)*np.exp(-6.25),c); return a+2/h*13.23,b-2/h*1.288
@njit(cache=True)
def sep1(C0,C1,deg,h,lam,n,vm,ns,nc,cap,out,val):      # n=1: s' on the start curve, coordinates (c0,-,c)
    F=np.empty((ns,ns,nc)); x=np.zeros(3); b_=np.zeros(3); mm=1 if n==1 else ns
    for a in range(ns):
        for b in range(mm):
            for d in range(nc):
                c=1.4*(d/(nc-1))**1.7
                if n==1: px,py=s0c(1.4*a/(ns-1),h)
                else: px,py=RAD*(2*a/(ns-1)-1),RAD*(2*b/(ns-1)-1)
                F[a,b,d]=gn(C0,C1,deg,h,lam,px,py,c,vm)
    for a in range(ns):
        for b in range(mm):
            for d in range(nc):
                f=F[a,b,d]
                if f<-1e8: continue
                ok=True
                for a2 in range(max(0,a-1),min(ns,a+2)):
                    for b2 in range(max(0,b-1),min(mm,b+2)):
                        for d2 in range(max(0,d-1),min(nc,d+2)):
                            if F[a2,b2,d2]>f: ok=False
                if not ok: continue
                x[2]=1.4*(d/(nc-1))**1.7; s0=.25; best=f
                if n==1: x[0]=1.4*a/(ns-1); x[1]=0.
                else: x[0]=RAD*(2*a/(ns-1)-1); x[1]=RAD*(2*b/(ns-1)-1)
                while s0>1e-6:
                    imp=False
                    for i in range(-1,2):
                        for j in range(-1,2):
                            for k in range(-1,2):
                                y0=x[0]+i*s0; y1=x[1]+j*s0; y2=min(1.4,max(0.,x[2]+k*s0*.25))
                                if n==1:
                                    y0=min(1.4,max(0.,y0)); y1=0.; px,py=s0c(y0,h)
                                else: px,py=y0,y1
                                v=gn(C0,C1,deg,h,lam,px,py,y2,vm)
                                if v>best+1e-13: best=v; b_[0]=y0; b_[1]=y1; b_[2]=y2; imp=True
                    if imp: x[:]=b_
                    else: s0*=.5
                if n==1: px,py=s0c(x[0],h)
                else: px,py=x[0],x[1]
                k=np.argmin(val); dup=False
                for m in range(cap):
                    if val[m]>-1e8 and abs(out[m,0]-px)+abs(out[m,1]-py)+abs(out[m,2]-x[2])<.003: dup=True
                if best>val[k] and not dup: val[k]=best; out[k,0]=px; out[k,1]=py; out[k,2]=x[2]
@njit(parallel=True,cache=True)
def sepn(C,deg,h,lam,vmin1,ns,nc,cap):
    N=C.shape[0]; out=np.zeros((N-1,cap,3)); val=np.full((N-1,cap),-1e9)
    for n in prange(1,N): sep1(C[n-1],C[n],deg,h,lam,n,vmin1 if n==1 else -1e9,ns,nc,cap,out[n-1],val[n-1])
    return val,out
class IP:
    def __init__(s,N,h,deg):
        s.N,s.h,s.deg=N,h,deg; nm=s.nm=(deg+1)*(deg+2)//2; s.vmin1=-VF[1]-2000/h; s.nx=3+N*nm; s.x=np.zeros(s.nx); s.x[0]=3.; s.cb=np.array([(h*VF[1]+100.)/SC,1.,-1.]); s.cst=h*VF[0]/SC      # border: lam, top, bot
        c=np.linspace(0,1.4,57); A0=np.array([acc(VF[0],VF[1]-W0,q) for q in c]); S0=A0+2/h*VF; A=np.array([acc(VF[0],VF[1],q) for q in c]); SN=2/h*VF-A; B0=mono(deg,S0[:,0]/SS,S0[:,1]/SS); BN=mono(deg,SN[:,0]/SS,SN[:,1]/SS); k=len(c); z=np.zeros(k); o=np.ones(k)
        # block n couples W_{n-1},W_n (n=0: only W_0 with top, n=N: only W_{N-1} with bot). rows: border(3) | W_{n-1} | W_n
        s.X=[None]*(N+1); s.b=[None]*(N+1); s.X[0]=np.c_[z,o,z,np.zeros((k,nm)),-B0]; s.b[0]=z.copy(); s.X[N]=np.c_[z,z,-o,BN,np.zeros((k,nm))]; s.b[N]=z.copy(); s.V=[np.zeros((0,3)) for _ in range(N+1)]; s.ex=ThreadPoolExecutor(int(os.environ.get('PROCS',2)))
        for n in range(1,N): s.X[n]=np.zeros((0,3+2*nm)); s.b[n]=np.zeros(0)
        s.lamrow=(0.,)
    def mk(s,n,V):
        h=s.h; ue=np.array([vel(*v,h) for v in V]); u,e=ue.T; M1=mono(s.deg,(4/h*u-V[:,0])/SS,(4/h*e-V[:,1])/SS); M0=mono(s.deg,V[:,0]/SS,V[:,1]/SS); z=np.zeros(len(V)); return np.c_[-h*e/SC,z,z,M0,-M1],h*u/SC
    def add(s,n,V,warm=False):
        if not len(V): return
        X,b=s.mk(n,V); s.X[n]=np.r_[s.X[n],X]; s.b[n]=np.r_[s.b[n],b]; s.V[n]=np.r_[s.V[n],V]
        if warm: d=max(1e-6,30*s.mu); v=X@s.loc(n,s.x)-b; q=np.maximum(v,d); s.s[n]=np.r_[s.s[n],q]; s.z[n]=np.r_[s.z[n],s.mu/q]
    def loc(s,n,x):
        nm=s.nm; o=np.zeros(3+2*nm); o[:3]=x[:3]
        if n>0: o[3:3+nm]=x[3+(n-1)*nm:3+n*nm]
        if n<s.N: o[3+nm:]=x[3+n*nm:3+(n+1)*nm]
        return o
    def acu(s,r,n,v):
        nm=s.nm; r[:3]+=v[:3]
        if n>0: r[3+(n-1)*nm:3+n*nm]+=v[3:3+nm]
        if n<s.N: r[3+n*nm:3+(n+1)*nm]+=v[3+nm:]
    def Atz(s,zs):
        r=np.zeros(s.nx); [s.acu(r,n,v) for n,v in enumerate(s.ex.map(lambda q:q[0].T@q[1],zip(s.X,zs)))]; return r
    def start(s,lam=3.,dl=5.):      # energy function: W_n = X|s|^2/2 + const, strictly feasible
        nm,N,h=s.nm,s.N,s.h; X=h*h*lam/(4*g)/SC; vs=np.sqrt(g/(3*lam*CD0)); kap=h*2/3*vs/SC+dl; pw=[(i,j) for i in range(s.deg+1) for j in range(s.deg+1-i)]; c=np.zeros(nm); c[pw.index((2,0))]=c[pw.index((0,2))]=X*SS*SS/4; c0=X*SS*SS/2; s.x[:]=0; s.x[0]=lam
        for n in range(N): s.x[3+n*nm:3+(n+1)*nm]=c; s.x[3+n*nm]=c0+kap*(N-1-n)
        s.x[1]=s.x[3]+X*50+100.; s.x[2]=0.
    def begin(s,mu=1.): s.s=[np.maximum(X@s.loc(n,s.x)-b,1e-3) for n,(X,b) in enumerate(zip(s.X,s.b))]; s.z=[mu/q for q in s.s]; s.mu=mu; s.c=np.zeros(s.nx); s.c[:3]=s.cb
    def shift(s,mg):         # raise the constants until every row holds with margin mg; then s=Ax-b, z=mu/s
        d=np.zeros(s.N+1)
        for n in range(1,s.N): d[n]=max(0.,mg-(s.X[n]@s.loc(n,s.x)-s.b[n]).min())
        c=np.cumsum(d[::-1])[::-1]        # W_n raised by sum of d over the steps after n
        for n in range(s.N): s.x[3+n*s.nm]+=c[n+1]+max(0.,mg-(s.X[s.N]@s.loc(s.N,s.x)).min())*0
        v=(s.X[s.N]@s.loc(s.N,s.x)).min(); s.x[3+np.arange(s.N)*s.nm]+=max(0.,mg-v); s.x[1]+=max(0.,mg-(s.X[0]@s.loc(0,s.x)).min())
    def restart(s,mu,mg): s.shift(mg); s.s=[X@s.loc(n,s.x)-b for n,(X,b) in enumerate(zip(s.X,s.b))]; s.z=[mu/q for q in s.s]; s.mu=mu
    def factor(s,reg):
        nm,N=s.nm,s.N; w=[z/q for z,q in zip(s.z,s.s)]; Hs=list(s.ex.map(lambda q:(q[0]*q[1][:,None]).T@q[0],zip(s.X,w))); Dg=[reg*np.eye(nm) for _ in range(N)]; Od=[None]*N; Bd=[np.zeros((3,nm)) for _ in range(N)]; Hb=reg*np.eye(3); a,b=slice(3,3+nm),slice(3+nm,None)
        for n,H in enumerate(Hs):
            Hb+=H[:3,:3]
            if n>0: Dg[n-1]+=H[a,a]; Bd[n-1]+=H[:3,a]
            if n<N: Dg[n]+=H[b,b]; Bd[n]+=H[:3,b]
            if 0<n<N: Od[n-1]=H[a,b]
        s.Ls=[];s.Fo=[];s.Fb=[]
        for n in range(N):
            D=Dg[n]; d=1/np.sqrt(np.diag(D)); D=D*d[:,None]*d[None]; e=0.
            while True:
                try: L=np.linalg.cholesky(D+e*np.eye(nm))/d[:,None]; break
                except np.linalg.LinAlgError: e=max(1e-14,e*10)
            Fo=solve_triangular(L,Od[n],lower=True) if n<N-1 else None; Fb=solve_triangular(L,Bd[n].T,lower=True); s.Ls.append(L); s.Fo.append(Fo); s.Fb.append(Fb)
            if n<N-1: Dg[n+1]-=Fo.T@Fo; Bd[n+1]-=Fb.T@Fo
            Hb-=Fb.T@Fb
        Hb[2,2]+=1e8*max(1.,Hb[2,2])
        s.Lb=np.linalg.cholesky(Hb+1e-13*np.diag(np.diag(Hb))+1e-14*np.eye(3))
    def solve(s,r):
        nm,N=s.nm,s.N; r=r.copy(); y=[None]*N
        for n in range(N):
            y[n]=solve_triangular(s.Ls[n],r[3+n*nm:3+(n+1)*nm],lower=True)
            if n<N-1: r[3+(n+1)*nm:3+(n+2)*nm]-=s.Fo[n].T@y[n]
            r[:3]-=s.Fb[n].T@y[n]
        d=np.zeros(s.nx); d[:3]=solve_triangular(s.Lb.T,solve_triangular(s.Lb,r[:3],lower=True),lower=False)
        for n in range(N-1,-1,-1): d[3+n*nm:3+(n+1)*nm]=solve_triangular(s.Ls[n].T,y[n]-s.Fb[n]@d[:3]-(s.Fo[n]@d[3+(n+1)*nm:3+(n+2)*nm] if n<N-1 else 0.),lower=False)
        return d
    def step(s):
        m=sum(len(q) for q in s.s); mu=s.mu=sum(z@q for z,q in zip(s.z,s.s))/m; rp=[q-(X@s.loc(n,s.x)-b) for n,(q,X,b) in enumerate(zip(s.s,s.X,s.b))]; reg=max(RMIN,RR*mu); s.w=np.ones(s.nx); s.w[:3]=0; s.w[3::s.nm]=0; rd=s.c+reg*s.w*s.x-s.Atz(s.z); rd[2]=0; s.factor(reg)
        def direc(rc):
            v=[a/q+z/q*r for a,q,z,r in zip(rc,s.s,s.z,rp)]; rhs=s.Atz(v)-rd; rhs[2]=0; dx=s.solve(rhs)
            for _ in range(2): Hd=s.Atz([z/q*(X@s.loc(n,dx)) for n,(z,q,X) in enumerate(zip(s.z,s.s,s.X))])+reg*dx; r_=rhs-Hd; r_[2]=0; dx+=s.solve(r_)
            ds=[X@s.loc(n,dx)-r for n,(X,r) in enumerate(zip(s.X,rp))]; dz=[(a-z*d)/q for a,z,d,q in zip(rc,s.z,ds,s.s)]; return dx,ds,dz
        def mx(v,d): return min([1.]+[float((-a[b<0]/b[b<0]).min()) for a,b in zip(v,d) if (b<0).any()])
        dx,ds,dz=direc([-q*z for q,z in zip(s.s,s.z)]); ap,ad=mx(s.s,ds),mx(s.z,dz); ma=sum((z+ad*b)@(q+ap*a) for z,b,q,a in zip(s.z,dz,s.s,ds))/m; sg=min(1.,max(1e-3,(ma/mu)**2 if min(ap,ad)>.1 else .5))
        rc=[sg*mu-q*z-a*b for q,z,a,b in zip(s.s,s.z,ds,dz)]; dx,ds,dz=direc(rc); ap,ad=mx(s.s,ds),mx(s.z,dz)
        for _ in range(NCOR):      # Gondzio's centrality correctors
            tp,td=min(1.,ap+.3),min(1.,ad+.3); tm=sg*mu; r2=[]
            for q,z,a,b,r in zip(s.s,s.z,ds,dz,rc): v=(q+tp*a)*(z+td*b); t=np.clip(v,.1*tm,10*tm)-v; r2.append(r+np.maximum(t,-10*tm))
            d2=direc(r2); a2,b2=mx(s.s,d2[1]),mx(s.z,d2[2])
            if a2+b2>ap+ad+.03: dx,ds,dz=d2; ap,ad=a2,b2; rc=r2
            else: break
        ap*=.98; ad*=.98; s.x+=ap*dx; s.x[2]=0.; s.s=[q+ap*a for q,a in zip(s.s,ds)]; s.z=[z+ad*b for z,b in zip(s.z,dz)]
        s.info=(mu,ap,ad,max(np.abs(r).max() for r in rp),np.abs(rd).max()); s.gap=mu*m
    def val(s): return SC*(s.cst+s.cb@s.x[:3])
    def C(s): return np.ascontiguousarray(s.x[3:].reshape(s.N,s.nm))
    def prune(s,tol,keep=6):
        for n in range(1,s.N):
            q=s.s[n]; k=(s.z[n]>tol*max(1e-12,s.z[n].max()))|(q<np.partition(q,min(len(q)-1,keep*s.nm))[min(len(q)-1,keep*s.nm)]); s.X[n]=s.X[n][k]; s.b[n]=s.b[n][k]; s.V[n]=s.V[n][k]; s.s[n]=q[k]; s.z[n]=s.z[n][k]
if __name__=='__main__':
    N,h,deg,T=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); out=sys.argv[5]; t0=time.time(); L=IP(N,h,deg); z=np.load('pt_%d.npz'%N)['z']; V=np.c_[z[:2*(N-1)].reshape(-1,2),z[2*(N-1)+1:2*(N-1)+N]]; rng=np.random.default_rng(int(os.environ.get('SEED',0))); Z0=np.zeros(L.nm); pv=z[-1]*(VF[0]+z[0:2*(N-1):2].sum())
    old=pickle.load(open(sys.argv[6],'rb')) if len(sys.argv)>6 else None
    ng=int(os.environ.get('NG',25)); cs=[0,.03,.07,.12,.2,.32,.5,.8,1.1,1.4]; ok=lambda q,vm=-1e9:gn(Z0,Z0,deg,h,0.,q[0],q[1],q[2],vm)>-1e8; gr=RAD*np.linspace(-1,1,ng); GR=[q for q in [(x,y,c) for x in gr for y in gr for c in cs] if ok(q)]+[q for q in [(RAD*.9999*np.cos(t),RAD*.9999*np.sin(t),c) for t in np.linspace(0,2*np.pi,2*ng+1) for c in cs] if ok(q)]; 
    for x in gr:
        for y in gr:
            w=[vel(x,y,c,h)[0] for c in cs]
            for k in range(len(cs)-1):
                if w[k]*w[k+1]<0:
                    lo,hi=cs[k],cs[k+1]; up_=w[k+1]>0
                    for _ in range(40): mi=.5*(lo+hi); q=vel(x,y,mi,h)[0]>0; lo,hi=(lo,mi) if q==up_ else (mi,hi)
                    q=(x,y,hi if up_ else lo); GR+=[q] if ok(q) else []
    print('grid',len(GR))
    sp=np.array([[2/h*u-acc(u,e,c)[0],2/h*e-acc(u,e,c)[1],c] for u,e,c in V])
    for n in range(1,N):
        if n==1: Q=[q for q in [(*s0c(c0,h),c) for c0 in np.linspace(0,1.4,29) for c in np.linspace(0,1.4,57)] if ok(q,L.vmin1)]
        else:
            Q=[sp[n-1]+rng.normal(size=3)*[1.,1.,.1]*q for q in np.r_[0,10**rng.uniform(-2.5,.5,60+3*L.nm)]]; Q=[q for q in [(x,y,min(1.4,max(0,c))) for x,y,c in Q] if ok(q)]+GR
        if old is not None and len(old['V'][n]): Q+=[tuple(v) for v in old['V'][n]]
        L.add(n,np.array(Q))
    L.start()
    if old is not None: L.x=old['x'].copy() if old['deg']==deg else L.x
    m=sum(len(b) for b in L.b); tg=float(os.environ.get('GAP',20.)); gp=float(os.environ.get('GAP0',2e6)); best=1e18; it=0; L.c=np.zeros(L.nx); L.c[:3]=L.cb; L.restart(gp/SC/m,gp/SC/m**.5/10); rnd=0; snap=[]; tr=1e9; nc=0
    def viol(x): return sum(max(0.,-(L.X[n]@L.loc(n,x)-L.b[n]).min()) for n in range(1,N))*SC
    while time.time()-t0<T:
        i0=it
        while time.time()-t0<T:
            L.step(); it+=1; mu,ap,ad,rp,rd=L.info
            if os.environ.get('VB'): print('   it',it,'mu %.1e gap %.1f steps %.2f %.2f rp %.0e rd %.0e'%(mu,L.gap*SC,ap,ad,rp,rd),'value %.1f'%L.val())
            if L.gap*SC<tr and rd<1e-1*min(1.,L.gap) and rp<1e-5: break
        gp=L.gap*SC; va,pts=sepn(L.C(),deg,h,L.x[0],L.vmin1,31,11,16); vi=SC*np.maximum(va.max(1),0).sum(); up=L.val()+vi
        for n in (0,N): up+=SC*max(0.,(L.b[n]-L.X[n]@L.loc(n,L.x)).max())
        if up<best: best=up; pickle.dump(dict(N=N,h=h,deg=deg,x=L.x,C=L.C(),lam=L.x[0],bound=up,V=[np.zeros((0,3))]+[v[q<1e-2] for v,q in zip(L.V[1:N],L.s[1:N])]+[np.zeros((0,3))]),open(out,'wb'))
        thr=max(1e-6,.03*gp/SC/N); done=gp<tg and vi<2*tg; m0=sum(len(b) for b in L.b); k=0
        print('round',rnd,'it',it,'(%d)'%(it-i0),'gap %.1f rp %.0e rd %.0e'%(gp,rp,rd),'value %.1f'%L.val(),'lam %.3f'%L.x[0],'violation %.1f'%vi,'bound %.1f best %.1f'%(up,best),'rows',m0,'%.0fs'%(time.time()-t0),flush=True); rnd+=1
        if done: break
        if rd<1e-2*min(1.,L.gap): snap=[q for q in snap if q[0]>1.5*gp]+[(gp,L.x.copy(),[z.copy() for z in L.z],L.mu)]
        old_=[len(b) for b in L.b]
        for n in range(1,N): q=va[n-1]>thr; L.add(n,pts[n-1][q]); k+=q.sum()
        if k:
            snap=[(a,x,[np.r_[z,np.zeros(len(b)-len(z))] for z,b in zip(zz,L.b)],mu_) for a,x,zz,mu_ in snap]; ch=[q for q in snap if viol(q[1])<.5*q[0]] or snap[:1]
            if ch:
                a,x,zz,mu_=ch[-1]; L.x=x.copy(); L.shift(max(1e-7,mu_*3)); L.s=[X@L.loc(n,L.x)-b for n,(X,b) in enumerate(zip(L.X,L.b))]; L.z=[np.where(z>0,z,mu_/q) for z,q in zip(zz,L.s)]; L.mu=mu_; tr=a/3 if a>1.5*gp else gp/4
            else: L.restart(L.mu,3*L.mu)
        else: tr=gp/4
        tr=max(tr,tg*.8)
    print('end N %d h %.4f deg %d value %.2f best bound %.2f point %.2f  its %d %.0fs'%(N,h,deg,L.val(),best,pv,it,time.time()-t0))
