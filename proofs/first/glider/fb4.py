"""numeric forward and backward dynamic programs on a grid (no proof): V_n(s) best reward from s at step n to the end, F_n(s) best reward from the start to s.   fb.py N GRID OUT"""
import os; from bs import *
from bs import wend
PEN=1000.
@njit(cache=True)
def velb(sx,sy,c,h):       # v with A(v,c)+(2/h)v=(sx,sy), largest root
    rx,ry=sx,sy+g; R=np.sqrt(rx*rx+ry*ry)
    if R<1e-12: return 0.,0.
    D=CD0+CD2*c*c; L=CL*c; q=2/h; a=D*D+L*L; x=np.sqrt(R/np.sqrt(a))+2*q/np.sqrt(a)
    for _ in range(60):
        f=((a*x-2*D*q)*x+q*q)*x*x-R*R; d=((4*a*x-6*D*q)*x+2*q*q)*x; y=x-f/d
        if not y<x-1e-14*x or d<=0: break
        x=y
    t=q*x-D*x*x; l=L*x*x; co=t/R; si=l/R      # R.v^=t, R.n^=l : v^ at angle th with cos(th-rho)=t/R, n^.R = R sin(rho-th)=l
    return x*(rx*co+ry*si)/R,x*(ry*co-rx*si)/R
@njit(cache=True)
def ipc(W,S0,x,y):
    m=W.shape[0]; dl=2*S0/(m-1); u=(x+S0)/dl; v=(y+S0)/dl; i=min(m-3,max(1,int(u))); j=min(m-3,max(1,int(v))); u-=i; v-=j
    if i-1>=0:
        lo=min(W[i,j],W[i+1,j],W[i,j+1],W[i+1,j+1])
        if lo<-1e8: return -1e9
    o=0.; a=(-u*(1-u)*(2-u)/6,(1+u)*(1-u)*(2-u)/2,(1+u)*u*(2-u)/2,-(1+u)*u*(1-u)/6); b=(-v*(1-v)*(2-v)/6,(1+v)*(1-v)*(2-v)/2,(1+v)*v*(2-v)/2,-(1+v)*v*(1-v)/6); mn=1e18; mx=-1e18
    for p in range(4):
        for q in range(4): w=W[i-1+p,j-1+q]; o+=a[p]*b[q]*w; mn=min(mn,w); mx=max(mx,w)
    if mn<-1e8 or mx-mn>1e4: o=(1-u)*((1-v)*W[i,j]+v*W[i,j+1])+u*((1-v)*W[i+1,j]+v*W[i+1,j+1])
    return min(mx,max(mn,o))
@njit(cache=True)
def ext(W,S0,RD,x,y):      # outside the circle RD: value at the nearest point minus a penalty, so no state is cut off
    r=np.sqrt(x*x+y*y)
    if r<=RD: return ipc(W,S0,x,y)
    return ipc(W,S0,x*RD/r,y*RD/r)-1e3*(r-RD)
@njit(parallel=True,cache=True)
def stp(W,S0,h,lam,back,nc,RD,ncap):      # one step; back: V_{n-1} from V_n, else F_n from F_{n-1}
    m=W.shape[0]; o=np.empty((m,m)); dl=2*S0/(m-1)
    for i in prange(m):
        F=np.empty(nc)
        for j in range(m):
            x=-S0+i*dl; y=-S0+j*dl; r=np.hypot(x,y); best=-1e9
            if True:
                def_=0
                for k in range(nc):
                    c=1.4*(k/(nc-1))**1.7; u,e=vel(x,y,c,h) if back else velb(x,y,c,h); sx=4/h*u-x; sy=4/h*e-y; F[k]=h*(u+lam*e)/SC+ext(W,S0,RD-.2,sx,sy)
                k=int(np.argmax(F)); best=F[k]
                if 0<k<nc-1 and F[k-1]>-1e8 and F[k+1]>-1e8:
                    lo=1.4*((k-1)/(nc-1))**1.7; hi=1.4*((k+1)/(nc-1))**1.7
                    for _ in range(12):
                        x1=hi-.618034*(hi-lo); x2=lo+.618034*(hi-lo); u,e=vel(x,y,x1,h) if back else velb(x,y,x1,h); f1=h*(u+lam*e)/SC+ext(W,S0,RD-.2,4/h*u-x,4/h*e-y); u,e=vel(x,y,x2,h) if back else velb(x,y,x2,h); f2=h*(u+lam*e)/SC+ext(W,S0,RD-.2,4/h*u-x,4/h*e-y)
                        if f1>f2: hi=x2
                        else: lo=x1
                        best=max(best,f1,f2)
            o[i,j]=best-(PEN*max(0.,r-9.95)**2 if best>-1e8 else 0.)
    return o
@njit(parallel=True,cache=True)
def stf(W,V,S0,h,lam,nc,RD):      # forward step F_n from F_{n-1}: the flat function F_{n-1}+V_{n-1} is interpolated, not F_{n-1}, so the maximum of F+V cannot grow by interpolation; W=F_{n-1}, V=V_{n-1}
    m=W.shape[0]; o=np.empty((m,m)); dl=2*S0/(m-1); G=W+V
    for i in prange(m):
        F=np.empty(nc)
        for j in range(m):
            x=-S0+i*dl; y=-S0+j*dl; r=np.hypot(x,y); best=-1e9
            for k in range(nc):
                c=1.4*(k/(nc-1))**1.7; u,e=velb(x,y,c,h); sx=4/h*u-x; sy=4/h*e-y; F[k]=h*(u+lam*e)/SC+ext(G,S0,RD-.2,sx,sy)-ext(V,S0,RD-.2,sx,sy)
            k=int(np.argmax(F)); best=F[k]
            if 0<k<nc-1 and F[k-1]>-1e8 and F[k+1]>-1e8:
                lo=1.4*((k-1)/(nc-1))**1.7; hi=1.4*((k+1)/(nc-1))**1.7
                for _ in range(12):
                    x1=hi-.618034*(hi-lo); x2=lo+.618034*(hi-lo); u,e=velb(x,y,x1,h); sx=4/h*u-x; sy=4/h*e-y; f1=h*(u+lam*e)/SC+ext(G,S0,RD-.2,sx,sy)-ext(V,S0,RD-.2,sx,sy); u,e=velb(x,y,x2,h); sx=4/h*u-x; sy=4/h*e-y; f2=h*(u+lam*e)/SC+ext(G,S0,RD-.2,sx,sy)-ext(V,S0,RD-.2,sx,sy)
                    if f1>f2: hi=x2
                    else: lo=x1
                    best=max(best,f1,f2)
            o[i,j]=best-(PEN*max(0.,r-9.95)**2 if best>-1e8 else 0.)
    return o
@njit(parallel=True,cache=True)
def f1(P,x,ks):
    m=len(x); o=np.empty((m,m))
    for i in prange(m):
        for j in range(m):
            b=-1e18
            for k in range(len(P)): b=max(b,P[k,2]-ks*((x[i]-P[k,0])**2+(x[j]-P[k,1])**2))
            o[i,j]=b
    return o
def points(h,lam,FC0):      # (s_1, reward of the first step) for a fine grid of c_0 (dense near 0) and c_1, with the exact ends of the range y_1>=0
    P=[]; vm=1.288-2000/h; cs=np.linspace(0,1.4,2001)
    for c0 in np.r_[0,np.geomspace(1e-5,min(.1,FC0),90),np.arange(.12,FC0,.02)]:
        q=s0c(c0,h); ok=[c for c in cs if vel(*q,c,h)[1]>=vm]
        if not ok: continue
        E=[]
        for a,b_ in ((ok[0],-1),(ok[-1],1)):
            lo=a; hi=min(1.4,max(0.,a+b_*(cs[1]-cs[0])))
            for _ in range(40):
                z=.5*(lo+hi)
                if vel(*q,z,h)[1]>=vm: lo=z
                else: hi=z
            E.append(lo)
        for c in np.r_[E,np.linspace(E[0],E[1],120)]: u,e=vel(*q,c,h); P.append((4/h*u-q[0],4/h*e-q[1],h*(u+lam*e)/SC))
    return np.array(P)
def run(N,h,lam,b,K,m,S0=13.,ks=4000.):
    x=np.linspace(-S0,S0,m); EX=.125*h*h*lam/g/SC; kap=h*2/3*np.sqrt(g/(3*lam*CD0))/SC; R2=x[:,None]**2+x**2; SM=max(np.dot(q,q) for q in (np.array(s0c(c,h)) for c in np.linspace(0,1.4,2001))); SL=min(np.dot(q,q) for q in (2/h*VF-np.array(acc(*VF,c)) for c in np.linspace(0,1.4,2001)))      # energy caps
    V=[None]*(N+1); V[N-1]=np.array([[wend(a,c,h,b,K)[0] for c in x] for a in x])
    for n in range(N-1,1,-1): V[n-1]=np.minimum(stp(V[n],S0,h,lam,True,48,S0,S0),(N-n)*kap+EX*(R2-SL))
    # start: F_1(s)=max over (c0,c1) with y_1>=0 of the reward - ks|s-s_1(c0,c1)|^2
    F=[None]*(N+1); P=[]; vm=1.288-2000/h
    FC0=ENV('FC0',1.5)      # largest first control of the forward table (larger ones lead below the ground, poly/y2)
    for c0 in np.r_[0,.001,.003,.006,.01,1.4*np.linspace(.01,1,70)]:
        if c0>FC0: continue
        q=s0c(c0,h)
        for c in 1.4*np.linspace(0,1,71):
            u,e=vel(*q,c,h)
            if e>=vm: P.append((4/h*u-q[0],4/h*e-q[1],h*(u+lam*e)/SC))
        lo,hi=0.,1.4      # edge y_1=0
        if vel(*q,1.4,h)[1]<vm and len(P):
            g_=[c for c in np.linspace(0,1.4,400) if vel(*q,c,h)[1]>=vm]
            if g_:
                for c in (g_[0],g_[-1]): u,e=vel(*q,c,h); P.append((4/h*u-q[0],4/h*e-q[1],h*(u+lam*e)/SC))
    if ENV('GAUGE',1)>0:      # smear on F+V, so that it cannot gain anything: F_1+V_1 = max_i (value of start i - KSG |s-s_i|^2)
        P=points(h,lam,min(FC0,1.4)); P[:,2]+=[ext(V[1],S0,S0-.2,a,c) for a,c in P[:,:2]]; F[1]=f1(P,x,ENV('KSG',600.))-V[1]
    else: F[1]=f1(np.array(P),x,ks)
    for n in range(2,N): F[n]=np.minimum(stf(F[n-1],V[n-1],S0,h,lam,48,S0),n*kap+EX*(SM-R2)) if ENV('GAUGE',1)>0 else np.minimum(stp(F[n-1],S0,h,lam,False,48,S0,S0),n*kap+EX*(SM-R2))
    return x,V,F
if __name__=='__main__':
    N,m=int(sys.argv[1]),int(sys.argv[2]); p=np.load('pt_%d.npz'%N); z,mu,h=p['z'],p['mu'],float(p['h']); lam=float(p['lam']); V_=np.c_[z[:2*(N-1)].reshape(-1,2),z[2*(N-1)+1:2*(N-1)+N]]; a=np.array([acc(*v) for v in V_]); s=2/h*V_[:,:2]+a; pv=h*(VF[0]+V_[:,0].sum())
    # self-test of velb
    r=np.random.default_rng(0); e=0
    for _ in range(200): u,w,c=r.random()*40+3,r.normal()*15,r.random()*1.4; q=np.array(acc(u,w,c))+2/h*np.array([u,w]); e=max(e,np.abs(np.array(velb(*q,c,h))-[u,w]).max())
    print('velb test',e); t0=time.time(); x,V,F=run(N,h,lam,ENV('b',-1281.152),ENV('K',1000.),m); cst=(h*VF[0]+lam*(h*VF[1]+100.))/SC
    print('time %.0fs'%(time.time()-t0))
    for n in list(range(1,N,9))+[N-1]:
        T=V[n]+F[n]+cst; i,j=np.unravel_index(np.argmax(T),T.shape); print('n',n,'max F+V+const %.2f at (%.2f,%.2f)'%(T.max(),x[i],x[j]),'path state (%.2f,%.2f)'%tuple(s[n-1]),'at path %.2f'%(ipc(V[n],13.,*s[n-1])+ipc(F[n],13.,*s[n-1])+cst),'best point %.2f'%(pv/SC),'states within 1%%: %d, 5%%: %d, 20%%: %d of %d'%((T>pv/SC*.99).sum(),(T>pv/SC*.95).sum(),(T>.8*pv/SC).sum(),(x[:,None]**2+x**2<98).sum()))
    np.savez_compressed(sys.argv[3],x=x,V=np.array([v if v is not None else np.zeros((m,m)) for v in V],np.float32),F=np.array([v if v is not None else np.zeros((m,m)) for v in F],np.float32),cst=cst)
