"""pq/cen.py NE nbasis slack seconds out: with v fixed to optimum-slack find value functions with all links >= t*D on a (tau,phi) grid in the FULL curve space; barrier Newton, t maximised, then centred"""
import sys; sys.path.insert(0,'pq'); from pq import *; import pickle
OPT={50:19746.5454,100:19746.5286,200:19746.52965}; SC=10.
class Cen:
    def __init__(s,p,v,rho):
        s.p=p; s.v=v; s.rho=rho; s.gam=1e-3; s.N1=p.n+1; s.ia,s.ib=np.triu_indices(s.N1); s.f=np.where(s.ia==s.ib,2**-.5,2**.5); s.nS=len(s.ia); s.nv=s.nS+1; s.tot=7*s.nv+1; s.blk={}; s.pts={k:set() for k in range(1,9)}
    def add(s,st,pts):
        p=s.p; N=p.nu+2 if st>1 else 2; Fs=[];Zo=[];Xo=[];D=[]; pts=[q for q in pts if q not in s.pts[st]]
        for tau,th in pts:
            s.pts[st].add((tau,th)); X,O=p.outobs(st,tau,th); O=O.copy(); O[:,0]/=SC; c=1/(1+np.linalg.norm(X[:,-1])); X[:,-1]*=c; O[:,-1]*=c
            if st==1: X=X[:,[0,-1]]; O=O[:,[0,-1]]
            F=O.T@O; 
            if st==1: F[0,0]-=s.v
            Z=np.zeros((s.N1,N)); Z[0,0]=1; Z[1:]=p.B.T@X; Fs.append(F); Zo.append(Z); Xo.append(X); D.append(np.ones(N))
        if not pts: return
        b=[np.array(Fs),np.array(Zo),np.array(Xo),np.array(D),list(pts)]
        s.blk[st]=b if st not in s.blk else [np.concatenate([s.blk[st][i],b[i]]) if i<4 else s.blk[st][4]+b[4] for i in range(5)]
    def unpack(s,y):
        Q={}
        for st in range(1,8): w=y[(st-1)*s.nv:st*s.nv]; S=np.zeros((s.N1,s.N1)); S[s.ia,s.ib]=w[:-1]; S[s.ib,s.ia]=w[:-1]; Q[st]=(S,w[-1])
        return Q,y[-1]
    def Ls(s,st,Q,t,want=False):
        F,Zo,Xo,D,_=s.blk[st]; L=F-t*np.eye(F.shape[1]); Ro=None
        if st<8: S,M=Q[st]; Ro=np.swapaxes(Xo,1,2)@Xo-np.swapaxes(Zo[:,1:],1,2)@Zo[:,1:]; L=L+np.swapaxes(Zo,1,2)@S@Zo-M*Ro
        if st>1: S,M=Q[st-1]; N=F.shape[1]; Zi=np.zeros((s.N1,N)); Zi[0,0]=1; Zi[1:,1:-1]=s.p.B.T; Ri=np.zeros((N,N)); Ri[1:-1,1:-1]=np.eye(s.p.nu)-s.p.B@s.p.B.T; L=L-Zi.T@S@Zi+M*Ri
        else: Zi=Ri=None
        return (L,Zo,Ro,Zi,Ri) if want else L
    def val(s,y,mu):
        Q,t=s.unpack(y); f=-t/mu
        if t<=-10: return np.inf
        f-=np.log(t+10)
        for st in s.blk:
            try: C=np.linalg.cholesky(s.Ls(st,Q,t))
            except np.linalg.LinAlgError: return np.inf
            f-=2*np.log(np.diagonal(C,axis1=1,axis2=2)).sum()
        for st in Q:
            S,M=Q[st]
            if not 0<M: return np.inf
            f+=s.gam/2*((S**2).sum()+M*M)-np.log(M)
        return f
    def newton(s,y,mu):
        Q,t=s.unpack(y); g=np.zeros(s.tot); H=np.zeros((s.tot,s.tot)); g[-1]=-1/mu-1/(t+10); H[-1,-1]=1/(t+10)**2; ia,ib,f=s.ia,s.ib,s.f; mult=np.where(ia==ib,1.,2.)
        kk=lambda K:(K[:,ia[:,None],ia]*K[:,ib[:,None],ib]+K[:,ia[:,None],ib]*K[:,ib[:,None],ia])
        for st in s.blk:
            L,Zo,Ro,Zi,Ri=s.Ls(st,Q,t,True); P=np.linalg.inv(L); P=.5*(P+np.swapaxes(P,1,2)); P2=P@P; T=s.tot-1
            g[T]+=np.trace(P,axis1=1,axis2=2).sum(); H[T,T]+=np.trace(P2,axis1=1,axis2=2).sum()      # dL/dt=-I
            prt=[]
            if st>1: prt.append(((st-2)*s.nv,-1.,np.broadcast_to(Zi,(len(L),)+Zi.shape),np.broadcast_to(Ri,L.shape)))
            if st<8: prt.append(((st-1)*s.nv,1.,Zo,Ro))
            c=[]
            for o,sg,Z,R in prt:
                ZP=Z@P; K=ZP@np.swapaxes(Z,1,2); PR=P@R; Kt=ZP@np.swapaxes(ZP,1,2); c.append((o,sg,Z,R,ZP,PR))
                sl=slice(o,o+s.nS); m=o+s.nS; g[sl]-=sg*mult*K[:,ia,ib].sum(0); g[m]+=sg*np.trace(PR,axis1=1,axis2=2).sum()
                H[sl,T]-=sg*mult*Kt[:,ia,ib].sum(0); H[m,T]+=sg*np.einsum('kij,kji->',PR,P)
            for i,(o,sg,Z,R,ZP,PR) in enumerate(c):
                for o2,sg2,Z2,R2,ZP2,PR2 in c[i:]:
                    K=ZP@np.swapaxes(Z2,1,2); h=sg*sg2*np.outer(f,f)*(K[:,ia[:,None],ia]*K[:,ib[:,None],ib]+K[:,ia[:,None],ib]*K[:,ib[:,None],ia]).sum(0)
                    H[o:o+s.nS,o2:o2+s.nS]+=h; m,m2=o+s.nS,o2+s.nS
                    a=(ZP@R2@np.swapaxes(ZP,1,2))[:,ia,ib].sum(0)*mult; H[o:o+s.nS,m2]-=sg*sg2*a
                    if o!=o2: b=(ZP2@R@np.swapaxes(ZP2,1,2))[:,ia,ib].sum(0)*mult; H[m,o2:o2+s.nS]-=sg*sg2*b
                    H[m,m2]+=sg*sg2*np.einsum('kij,kji->',PR,PR2)
        for st in Q:
            S,M=Q[st]; o=(st-1)*s.nv; g[o+s.nS]+=s.gam*M-1/M; H[o+s.nS,o+s.nS]+=1/M**2+s.gam; g[o:o+s.nS]+=s.gam*mult*S[ia,ib]; k_=np.arange(o,o+s.nS); H[k_,k_]+=s.gam*mult
        U=np.triu(H); H=U+U.T-np.diag(np.diag(H)); d=1/np.sqrt(np.diag(H)); import scipy.linalg as sl_; c_=sl_.cho_factor(H*np.outer(d,d)+1e-13*np.eye(s.tot)); dy=-d*sl_.cho_solve(c_,d*g); return g,dy,float(-(g@dy))
    def centre(s,y,mu,tol=1e-3,mx=40,log=None):
        f=s.val(y,mu); assert np.isfinite(f)
        for k in range(mx):
            g,dy,dec=s.newton(y,mu); a=1.
            if dec>=.1:
                while a<1e4 and np.isfinite(s.val(y+2*a*dy,mu)): a*=2      # reach of the feasible set along dy, then stay at most 70% of the way
                while not np.isfinite(s.val(y+a*dy,mu)): a*=.7
                a*=.7
            fn=s.val(y+a*dy,mu)
            while a>1e-9 and dec>1e-6:
                f2=s.val(y+.6*a*dy,mu)
                if f2<fn or not fn<=f-1e-4*a*dec: a*=.6; fn=f2
                else: break
            if not np.isfinite(fn): break
            y=y+a*dy; f=fn
            if dec<tol: break
        return y,k+1,dec
def grid(p,nt,nh):
    a=np.unique(np.round(np.r_[0,1e-3,np.linspace(.01,.3,nt),np.linspace(.35,.95,max(4,nt//2)),.98,.995,1.],6)); return [float(x) for x in a],[float(x) for x in np.linspace(0,1,nh)]
if __name__=='__main__':
    NE,n,slack,TL,fo=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]; rho=1e3; t0=time.time(); p=Pop(NE,n,na=int(sys.argv[6])); opt=OPT[NE]; print('size of the oscillating shapes left',np.array2string(p.sa[:9],precision=2)); C=Cen(p,(opt-slack)/(SC*SC*1e3),rho); ta,th=grid(p,8,4)
    for st in range(1,9): C.add(st,[(float(p.tau0[st-1]),float(p.th0b[st-1]) if st>1 else 0.)]+[(a,b) for a in ta for b in (th if st>1 else [0.])])
    print('cones',sum(len(b[0]) for b in C.blk.values()),'variables',C.tot,'%.1fs'%(time.time()-t0),flush=True); y=np.zeros(C.tot); 
    for st in range(1,8): y[st*C.nv-1]=1e-2
    y[-1]=-5.; mu=1e-4
    if len(sys.argv)>7: w=pickle.load(open(sys.argv[7],'rb')); assert np.allclose(w[3],p.B); y=w[5]; mu=w[6]; y[-1]-=.02*abs(y[-1])
    assert np.isfinite(C.val(y,mu))
    while time.time()-t0<TL:
        y,k,dec=C.centre(y,mu,tol=.3,mx=120); Q,t=C.unpack(y); print('mu %.1e newton %d dec %.1e t %.3e'%(mu,k,dec,t),'M',np.array2string(np.array([Q[s][1] for s in Q]),precision=1),'|S|',np.array2string(np.array([abs(np.linalg.eigvalsh(Q[s][0])).max() for s in Q]),precision=1),'%.0fs'%(time.time()-t0),flush=True); pickle.dump((NE,n,SC,p.B,C.v,y,mu,[list(C.pts[s]) for s in range(1,9)]),open(fo,'wb'))
        if mu<1e-13: break
        mu*=.2
