"""popdynm: quadratic value functions down the chain, on the whole curve space.  State after stage s: x = collocation values / sqrt(2NE).  Exit rate z=k*h in [0,inf] via tau=z/(1+z), transfer g=theta*k, theta in [0,1].
Q_s(x) = (1,B'x) S_s (1,B'x)' - M_s |x-BB'x|^2.  Links: F_s(out)+Q_s(out)-Q_{s-1}(in) >= 0 on (1,x,c0); first: F_1+Q_1 >= v."""
import numpy as np, scipy.sparse as sp, clarabel, sys, time
s3=3**.5; t1,t2=.5-s3/6,.5+s3/6
def data(NE): return np.loadtxt('runs/popdynm%d_data.txt'%NE)/1e3
def maps(tau,NE):
    """state = outflow x=k*c.  c' = phi*u - k*c, u = outflow of the stage before, phi in [0,1].  returns flow maps Cu,Cb (x at coll points = phi*Cu@u + c0*Cb) and count maps Ou,Ob (c at the 21 times). tau=kh/(1+kh)"""
    # element: h*c' = a1+a2 t, c=v+a1 t+a2 t^2/2 ; (1-tau)(a1+a2 ti)+tau*c(ti)=(1-tau)*h*u_i ; x(ti)=u_i-(a1+a2 ti)/h
    h=10./NE; p=1-tau; q=tau; A=np.array([[p+q*t1,p*t1+q*t1*t1/2],[p+q*t2,p*t2+q*t2*t2/2]]); Ai=np.linalg.inv(A); nu=2*NE; v=np.zeros(1+nu); v[0]=1; Co=np.zeros((nu,1+nu)); Ob=np.zeros((21,1+nu)); it=0
    for e in range(NE):
        U=np.zeros((2,1+nu)); U[0,1+2*e]=1; U[1,2+2*e]=1; W=Ai@(p*h*U-q*v)
        while it<21 and NE*it/20<e+1-1e-9: s=NE*it/20-e; Ob[it]=v+W[0]*s+W[1]*s*s/2; it+=1
        Co[2*e]=U[0]-(W[0]+W[1]*t1)/h; Co[2*e+1]=U[1]-(W[0]+W[1]*t2)/h; v=v+W[0]+W[1]/2
    if it==20: Ob[20]=v
    return Co[:,1:],Co[:,0],Ob[:,1:],Ob[:,0]
class Pop:
    def __init__(s,NE,n,seed=0,na=0):
        s.NE=NE; s.nu=2*NE; s.r=(2*NE)**.5; s.Y=data(NE); s.mp={}; h=10./NE; s.h=h
        g=np.array([.692,.80768,.46535,.47108,.48217,.64376,.54229]); m=np.array([.27431,.10251,.24818,.10718,.00141,0,.31998,.43919]); s.k0=np.r_[g,0]+m; s.g0=g; s.th0=np.r_[0,g/s.k0[:7]]; s.tau0=s.k0*h/(1+s.k0*h); s.th0b=s.th0
        rng=np.random.default_rng(seed); cur=[]
        for r in range(150):
            kk=s.k0*np.exp(rng.normal(0,.8,8)); x=np.zeros(s.nu)
            for i in range(8): C,b,_,_=s.m(kk[i]*h/(1+kk[i]*h),keep=False); x=min(1,(s.th0[i] if i else 0)*np.exp(rng.normal(0,.4)))*C@x+rng.exponential(10)*b/s.r; cur.append(x/np.linalg.norm(x))
        U,sv,_=np.linalg.svd(np.array(cur).T,full_matrices=False); s.B=U[:,:n]; s.sv=sv/sv[0]; s.sa=None
        if na:      # shapes of a stage that starts with people and has a large exit rate (collocation artefacts included)
            T=np.r_[np.linspace(.4,.95,12),.97,.98,.99,.995,.998,.999,.9999,1.]; b=np.array([s.m(t,keep=False)[1]/s.r for t in T]).T; b=b/np.linalg.norm(b,axis=0); b=b-s.B@(s.B.T@b); U,sv,_=np.linalg.svd(b,full_matrices=False); s.sa=sv; s.B=np.linalg.qr(np.hstack([s.B,U[:,:na]]))[0]
        s.n=s.B.shape[1]
    def m(s,tau,keep=True):
        t=round(float(tau),12)
        if t in s.mp: return s.mp[t]
        r=maps(t,s.NE)
        if keep and len(s.mp)<3000: s.mp[t]=r
        return r
    def outobs(s,st,tau,th):
        """linear maps from (1,x,c0): X (nu x N) normalised out state, O (21 x N) residual obs-data of stage st (1-based)"""
        Cu,Cb,Ou,Ob=s.m(tau); N=s.nu+2; X=np.zeros((s.nu,N)); X[:,1:-1]=th*Cu; X[:,-1]=Cb/s.r; O=np.zeros((21,N)); O[:,0]=-s.Y[:,st-1]; O[:,1:-1]=th*Ou*s.r; O[:,-1]=Ob; return X,O
def quad(p,Sm,M,X,N):     # Q(out) for X: (1,x,c0)->x ; Sm on (1,B'x)
    Z=np.zeros((p.n+1,N)); Z[0,0]=1; Z[1:]=p.B.T@X; Z[0]=0; Z[0,0]=1; return Z.T@Sm@Z-M*(X.T@X-Z[1:].T@Z[1:])
def link(p,st,tau,th,Q):
    """full matrix of link st (2..8)"""
    X,O=p.outobs(st,tau,th); N=p.nu+2; L=O.T@O
    if st<8: L+=quad(p,*Q[st],X,N)
    I=np.zeros((p.nu,N)); I[:,1:-1]=np.eye(p.nu); return L-quad(p,*Q[st-1],I,N)
def first(p,tau,Q,v):
    X,O=p.outobs(1,tau,0.); T=np.zeros((p.nu+2,2)); T[0,0]=1; T[-1,1]=1; L=O.T@O+quad(p,*Q[1],X,p.nu+2); L=T.T@L@T; L[0,0]-=v; return L
