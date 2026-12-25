"""pq/pd.py NE nsmooth nosc slack seconds out [start.pkl]: primal-dual interior point (HKM direction, predictor-corrector) for  max t : every link matrix - t*I >= 0  on a rate grid, full curve space"""
import sys; sys.path.insert(0,'pq'); from cen import *; import scipy.linalg as sl
sym=lambda A:.5*(A+np.swapaxes(A,-1,-2)); T_=lambda A:np.swapaxes(A,-1,-2)
class PD(Cen):
    def parts(s,st):
        F,Zo,Xo,D,_=s.blk[st]; m=len(F); N=F.shape[1]; r=[]
        if st>1: Zi=np.zeros((s.N1,N)); Zi[0,0]=1; Zi[1:,1:-1]=s.p.B.T; Ri=np.zeros((N,N)); Ri[1:-1,1:-1]=np.eye(s.p.nu)-s.p.B@s.p.B.T; r.append(((st-2)*s.nv,-1.,np.broadcast_to(Zi,(m,)+Zi.shape),np.broadcast_to(Ri,(m,N,N))))
        if st<8: r.append(((st-1)*s.nv,1.,Zo,s.Ro(st)))
        return r
    def Ro(s,st):
        c=s.__dict__.setdefault('_ro',{}); k=(st,len(s.blk[st][0]))
        if k not in c: _,Zo,Xo,_,_=s.blk[st]; c[k]=T_(Xo)@Xo-T_(Zo[:,1:])@Zo[:,1:]
        return c[k]
    def lin(s,st,dy):          # sum dy_i A_i for link st
        Q,t=s.unpack(dy); N=s.blk[st][0].shape[1]; L=np.broadcast_to(-t*np.eye(N),s.blk[st][0].shape).copy()
        for o,sg,Z,R in s.parts(st): S,M=Q[o//s.nv+1]; L+=sg*(T_(Z)@S@Z-M*R)
        return L
    def adj(s,X,XB,xm):        # A(X): vector of <A_i,X>
        g=np.zeros(s.tot); mult=np.where(s.ia==s.ib,1.,2.)
        for st in s.blk:
            g[-1]-=np.trace(X[st],axis1=1,axis2=2).sum()
            for o,sg,Z,R in s.parts(st): K=Z@X[st]@T_(Z); g[o:o+s.nS]+=sg*mult*sym(K)[:,s.ia,s.ib].sum(0); g[o+s.nS]-=sg*np.einsum('kij,kij->',X[st],R)
        for st in range(1,8):
            o=(st-1)*s.nv
            for q,sg in enumerate((1.,-1.)): g[o:o+s.nS]+=sg*mult*XB[st-1,q][s.ia,s.ib]
            g[o+s.nS]+=xm[st-1]
        return g
    def schur(s,X,P,XB,PB,xm,pm):
        H=np.zeros((s.tot,s.tot)); ia,ib,f=s.ia,s.ib,s.f; mult=np.where(ia==ib,1.,2.); T=s.tot-1; A,B_=ia[:,None],ib[:,None]
        four=lambda KX,KP:.5*np.outer(f,f)*(KX[:,B_,ia]*KP[:,A,ib]+KX[:,B_,ib]*KP[:,A,ia]+KX[:,A,ia]*KP[:,B_,ib]+KX[:,A,ib]*KP[:,B_,ia]).sum(0)
        for st in s.blk:
            x,p=X[st],P[st]; xp=x@p; H[T,T]+=np.trace(xp,axis1=1,axis2=2).sum(); pr=[(o,sg,Z,R,Z@x,Z@p) for o,sg,Z,R in s.parts(st)]
            for i,(o,sg,Z,R,ZX,ZP) in enumerate(pr):
                sl_=slice(o,o+s.nS); m=o+s.nS; H[sl_,T]-=sg*mult*sym(ZX@T_(ZP))[:,ia,ib].sum(0); H[m,T]+=sg*np.einsum('kij,kji->',R,xp)
                for o2,sg2,Z2,R2,ZX2,ZP2 in pr[i:]:
                    q=sg*sg2; H[sl_,o2:o2+s.nS]+=q*four(ZX@T_(Z2),ZP@T_(Z2)); m2=o2+s.nS; H[sl_,m2]-=q*mult*sym(ZX@R2@T_(ZP))[:,ia,ib].sum(0)
                    if o2!=o: H[m,o2:o2+s.nS]-=q*mult*sym(ZX2@R@T_(ZP2))[:,ia,ib].sum(0)
                    H[m,m2]+=q*np.einsum('kij,kji->',R@x,R2@p)
        for st in range(1,8):
            o=(st-1)*s.nv; H[o+s.nS,o+s.nS]+=xm[st-1]*pm[st-1]
            for q in range(2): H[o:o+s.nS,o:o+s.nS]+=four(XB[st-1,q][None],PB[st-1,q][None])
        U=np.triu(H); return U+U.T-np.diag(np.diag(H))
def reach(A,dA):    # largest a with A+a dA >= 0 (batched)
    C=np.linalg.cholesky(A); W=np.linalg.solve(C,T_(np.linalg.solve(C,dA))); e=np.linalg.eigvalsh(sym(W))[...,0].min(); return np.inf if e>=0 else -1/e
def run(C,y,TL,fo=None,t0=None,tolgap=1e-9,verbose=True,stop=None,rho=1e4,mu0=None):
    t0=t0 or time.time(); K=list(C.blk); I1=np.eye(C.N1); c=np.zeros(C.tot); c[-1]=1.
    def slack(y): Q,t=C.unpack(y); return {st:C.Ls(st,Q,t) for st in K},np.array([[rho*I1+Q[st][0],rho*I1-Q[st][0]] for st in range(1,8)]),np.array([Q[st][1] for st in range(1,8)])
    S,SB,sm=slack(y); P={k:sym(np.linalg.inv(S[k])) for k in K}; N=sum(S[k].shape[0]*S[k].shape[1] for k in K)+14*C.N1+7; m0=mu0 or 1/sum(np.trace(P[k],axis1=1,axis2=2).sum() for k in K)
    X={k:m0*P[k] for k in K}; XB=m0*np.linalg.inv(SB); xm=m0/sm; gap=lambda X,XB,xm,S,SB,sm:(sum(np.einsum('kij,kij->',X[k],S[k]) for k in K)+np.einsum('abij,abij->',XB,SB)+xm@sm)/N
    for it in range(200):
        P={k:sym(np.linalg.inv(S[k])) for k in K}; PB=np.linalg.inv(SB); pm=1/sm; mu=gap(X,XB,xm,S,SB,sm); rp=np.abs(c+C.adj(X,XB,xm)).max(); H=C.schur(X,P,XB,PB,xm,pm); d=1/np.sqrt(np.diag(H)); Hs=H*np.outer(d,d); r=0.
        while True:
            try: cf=sl.cho_factor(Hs+r*np.eye(C.tot)); break
            except np.linalg.LinAlgError: r=max(10*r,1e-15)
        def solve(b):
            x=sl.cho_solve(cf,d*b)
            for _ in range(3): x+=sl.cho_solve(cf,d*b-Hs@x)
            return d*x
        def direction(sig,Ca=None,CB=None,cm=None):
            E={k:sig*mu*P[k]-(Ca[k] if Ca else 0) for k in K}; EB=sig*mu*PB-(CB if CB is not None else 0); em=sig*mu*pm-(cm if cm is not None else 0); dy=solve(c+C.adj(E,EB,em)); dS={k:C.lin(k,dy) for k in K}; Q,_=C.unpack(dy); dB=np.array([[Q[st][0],-Q[st][0]] for st in range(1,8)]); dm=np.array([Q[st][1] for st in range(1,8)])
            dX={k:E[k]-X[k]-sym(X[k]@dS[k]@P[k]) for k in K}; return dy,dS,dB,dm,dX,EB-XB-sym(XB@dB@PB),em-xm-xm*dm*pm
        def steps(D):
            dy,dS,dB,dm,dX,dXB,dxm=D; ad=min([reach(S[k],dS[k]) for k in K]+[reach(SB,dB)]+[(-sm/dm)[dm<0].min() if (dm<0).any() else np.inf]); ap=min([reach(X[k],dX[k]) for k in K]+[reach(XB,dXB)]+[(-xm/dxm)[dxm<0].min() if (dxm<0).any() else np.inf]); return ap,ad
        D=direction(0.); ap,ad=steps(D); a,b=min(1,ap),min(1,ad); ma=gap({k:X[k]+a*D[4][k] for k in K},XB+a*D[5],xm+a*D[6],{k:S[k]+b*D[1][k] for k in K},SB+b*D[2],sm+b*D[3]); sig=min(1.,max(1e-4,(ma/mu)**2 if min(a,b)>.1 else .8))
        D=direction(sig,{k:sym(D[4][k]@D[1][k]@P[k]) for k in K},sym(D[5]@D[2]@PB),D[6]*D[3]*pm); ap,ad=steps(D); g=.9 if min(ap,ad)<1 else .95; a,b=min(1,g*ap),min(1,g*ad)
        y=y+b*D[0]; S,SB,sm=slack(y); X={k:sym(X[k]+a*D[4][k]) for k in K}; XB=XB+a*D[5]; xm=xm+a*D[6]
        if verbose: print('it %2d t %.4e gap %.2e primal residual %.1e steps %.2f %.2f sigma %.1e reg %.0e'%(it,y[-1],mu*N,rp,a,b,sig,r),'%.0fs'%(time.time()-t0),flush=True)
        if fo: pickle.dump(dict(NE=C.p.NE,B=C.p.B,v=C.v,y=y,pts=[C.blk[st][4] if st in C.blk else [] for st in range(1,9)],w={k:np.trace(X[k],axis1=1,axis2=2) for k in K},gap=mu*N,rp=rp),open(fo,'wb'))
        if min(a,b)<1e-6 or (mu*N<tolgap and rp<1e-6) or time.time()-t0>TL or (stop and stop(y,mu*N,rp)): break
    return y,X,mu*N
def missing(C,X):
    """second moments of the states outside the basis, collected over all links from the primal solution"""
    p=C.p; Pr=np.eye(p.nu)-p.B@p.B.T; G=np.zeros((p.nu,p.nu)); w={}
    for st in C.blk:
        x=X[st]; Xo=C.blk[st][2]; w[st]=np.trace(x,axis1=1,axis2=2)
        if st>1: G+=x[:,1:-1,1:-1].sum(0)
        if st<8: G+=(Xo@x@T_(Xo)).sum(0)
    e,V=np.linalg.eigh(Pr@G@Pr); return e[::-1],V[:,::-1],w
if __name__=='__main__':
    NE,n,na,slack,TL,fo,add,rounds=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),sys.argv[6],int(sys.argv[7]),int(sys.argv[8]); t0=time.time(); p=Pop(NE,n,na=na)
    if len(sys.argv)>9: p.B=pickle.load(open(sys.argv[9],'rb'))['B']; p.n=p.B.shape[1]
    for rd in range(rounds):
        C=PD(p,(OPT[NE]-slack)/(SC*SC*1e3),1e3); ta,th=grid(p,8,4)
        for st in range(1,9): C.add(st,[(float(p.tau0[st-1]),float(p.th0b[st-1]) if st>1 else 0.)]+[(a,b) for a in ta for b in (th if st>1 else [0.])])
        y=np.zeros(C.tot)
        for st in range(1,8): y[st*C.nv-1]=1.
        y[-1]=-5.; y,X,g=run(C,y,TL,fo,t0,verbose='v' in sys.argv,stop=lambda y,g,rp:(y[-1]+g<-1e-5 and g<.03*abs(y[-1]) and rp<1e-6) or (y[-1]>0 and g<y[-1]))
        e,V,w=missing(C,X); print('round',rd,'basis',p.n,'variables',C.tot,'margin %.4e'%y[-1],'gap %.1e'%g,'missing shapes',np.array2string(e[:8],precision=1),'%.0fs'%(time.time()-t0),flush=True)
        L=sorted([(float(w[st][k]),st,C.blk[st][4][k]) for st in w for k in range(len(w[st]))],reverse=True)[:7]; print('   weight',[(round(a,3),b,round(c[0],3),round(c[1],2)) for a,b,c in L],flush=True)
        if y[-1]>0 or time.time()-t0>TL: break
        p.B=np.linalg.qr(np.hstack([p.B,V[:,:add]]))[0]; p.n=p.B.shape[1]
