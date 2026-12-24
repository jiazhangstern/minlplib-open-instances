"""tightening loop for the cone relaxation.  Assume kap <= k_T <= U.  Boxes on p_ti, d_ti, k_t, and on the left eigenvectors psi_t are derived; if the chain inequality becomes infeasible then k_T < kap.
k_t - k_{t+1} = a * sum psi_i p_ti (Gp_t)_i / sum psi_i p_ti   with psi the left Perron vector of diag(K_{t+1})G  (from psi' diag(K_t - a p_t) G p_t)."""
import multiprocessing as mp; from nuccone import *; from scipy.optimize import linprog
class C2(Cone):
    def __init__(s,nm,L=None,caps=(1.,.75,.5,.25,1.25)):
        super().__init__(nm); s.caps=caps; n,T=s.n,s.T; cap=s.a*2./n; s.L=L
        for t in range(T): s.du[t]=np.minimum(s.du[t],cap*((L-1)*(T-1)+t)) if L else 1.08
        s.kl=None; s.ku=None
    def rows(s):            # static description: list of (dict,rhs) for <=, eq rows and cone rows ; variables scaled as in Cone
        n,T,a,G,sd=s.n,s.T,s.a,s.G,s.sd; P=lambda t,i:n+t*n+i; E=lambda t,i:n+n*T+t*n+i; e=a/(n*sd); R=[]; pl,pu,dl,du=s.pl*n,s.pu*n,s.dl/sd,s.du/sd; nzG=[np.nonzero(G[i])[0] for i in range(n)]
        def comb(*q):
            o={}
            for x,d in q:
                for j,y in d.items(): o[j]=o.get(j,0.)+x*y
            return o
        for t in range(T):
            vl=G@pl[t]; vu=G@pu[t]
            for i in range(n):
                D={i:1.,**{P(u,i):e for u in range(t)}}; p={P(t,i):1.}; ee={E(t,i):1.}; v={P(t,j):G[i,j] for j in nzG[i]}
                R+=[(p,pu[t,i]),(comb((-1,p)),-pl[t,i]),(D,du[t,i]),(comb((-1,D)),-dl[t,i])]
                R+=[(comb((1,ee),(-dl[t,i],p),(-pu[t,i],D)),-dl[t,i]*pu[t,i]),(comb((1,ee),(-du[t,i],p),(-pl[t,i],D)),-du[t,i]*pl[t,i]),(comb((-1,ee),(dl[t,i],p),(pl[t,i],D)),dl[t,i]*pl[t,i]),(comb((-1,ee),(du[t,i],p),(pu[t,i],D)),du[t,i]*pu[t,i])]
                # K v = k p , K=1.2-sd D in [Kl,Ku], v in [vl,vu]:   kl p <= McCormick upper(K v),  ku p >= McCormick lower(K v)
                Ku,Kl=1.2-sd*dl[t,i],1.2-sd*du[t,i]; Kc=lambda x,o:(comb((x*-sd,D),(o,v)),x*1.2)      # x*K+o*v = dict + const
                for (x,o,k0) in ((vl[i],Ku,-Ku*vl[i]),(vu[i],Kl,-Kl*vu[i])): d_,c_=Kc(x,o); R.append((comb((s.kl[t],p),(-1,d_)),c_+k0))
                for (x,o,k0) in ((vl[i],Kl,-Kl*vl[i]),(vu[i],Ku,-Ku*vu[i])): d_,c_=Kc(x,o); R.append((comb((-s.ku[t],p),(1,d_)),-c_-k0))
        return R
    def build(s):
        n,T,a,G,sd=s.n,s.T,s.a,s.G,s.sd; nf=len(s.caps); nv=n+2*n*T+nf*n*(T-1)+1; P=lambda t,i:n+t*n+i; E=lambda t,i:n+n*T+t*n+i; Fv=lambda j,t,i:n+2*n*T+(j*(T-1)+t)*n+i; R=s.rows(); qq=s.AA/s.m; e=a/(n*sd); pl,pu=s.pl*n,s.pu*n; r=[];c=[];v=[];b=[]
        def row(d,rhs):
            k=len(b)
            for j,x in d.items(): r.append(k);c.append(j);v.append(x)
            b.append(rhs)
        for t in range(T): row({P(t,i):1. for i in range(n)},float(n))
        neq=len(b)
        for d,x in R: row(d,x)
        for j,cp in enumerate(s.caps):        # F<=c p ; F<= e+ a/2 p^2 (secant) ; sum 2 a F >= m phi_c(A/m) (1+S)
            cp=cp*qq; ph=qq*qq if qq<=cp else 2*cp*qq-cp*cp; rh=s.m*ph/(2*a*sd/n)
            for t in range(T-1):
                for i in range(n): row({Fv(j,t,i):1.,P(t,i):-cp/sd},0.); row({Fv(j,t,i):1.,E(t,i):-1.,P(t,i):-e/2*(pl[t,i]+pu[t,i])},-e/2*pl[t,i]*pu[t,i])
            row({**{Fv(j,t,i):-1. for t in range(T-1) for i in range(n)},nv-1:rh},-rh)
        s.srow=len(b); row({nv-1:-1.},0.); row({nv-1:1.},10.); nin=len(b)-neq; cones=[clarabel.ZeroConeT(neq),clarabel.NonnegativeConeT(nin)]
        for t in range(T):
            for i in range(n):
                u={P(t,i):1.2,E(t,i):-sd}; w={P(t,j):G[i,j] for j in np.nonzero(G[i])[0]}; q=dict(u); z=dict(u)
                for j,x in w.items(): q[j]=q.get(j,0.)+x; z[j]=z.get(j,0.)-x
                row({j:-x for j,x in q.items()},0.); row({j:-x for j,x in z.items()},0.); row({P(t,i):-2*np.sqrt(s.kl[t])},0.); cones.append(clarabel.SecondOrderConeT(3))
        s.M=sparse.csc_matrix((v,(r,c)),shape=(len(b),nv)); s.b=np.array(b); s.cones=cones; s.nv=nv
    def opt(s,q,relax=False):      # minimise q.x ; returns safe (dual) value or None when infeasible
        st=clarabel.DefaultSettings(); st.verbose=False; st.max_threads=1; b=s.b
        if relax: b=b.copy(); b[s.srow]=1.
        z=clarabel.DefaultSolver(sparse.csc_matrix((s.nv,s.nv)),q,s.M,b,s.cones,st).solve(); S=str(z.status)
        if S=='PrimalInfeasible': return None
        if S not in('Solved','AlmostSolved'): return -np.inf
        return min(z.obj_val,z.obj_val_dual)-1e-7
    def slack(s): q=np.zeros(s.nv); q[-1]=-1.; f=s.opt(q,True); return None if f is None else -f
def job(a):
    t,i,kind=a; s=W; n,T=s.n,s.T; q=np.zeros(s.nv); e=s.a/(n*s.sd); out=[]
    if kind=='p': q[n+t*n+i]=1.
    elif kind=='d': q[i]=1.; q[[n+u*n+i for u in range(t)]]=e
    for sg in (1.,-1.):
        f=s.opt(sg*q); 
        if f is None: return a,None
        out.append(sg*f)
    return a,out
def psibox(s,Kl,Ku,kl,ku):          # left eigenvector psi: k psi_j = sum_i psi_i K_i G_ij, sum psi = n
    n=s.n; A=[];b=[]
    for j in range(n):
        r=-(Ku*s.G[:,j])/kl; r[j]+=1; A.append(r); r=(Kl*s.G[:,j])/ku; r[j]-=1; A.append(r); b+=[0,0]
    lo=np.zeros(n);hi=np.zeros(n)
    for j in range(n):
        c=np.zeros(n);c[j]=1; r1=linprog(c,A,b,np.ones((1,n)),[n],bounds=(0,None),method='highs'); r2=linprog(-c,A,b,np.ones((1,n)),[n],bounds=(0,None),method='highs'); lo[j]=r1.fun-1e-7 if r1.status==0 else 0; hi[j]=-r2.fun+1e-7 if r2.status==0 else n
    return np.maximum(lo,0),hi
def wavg(v,wl,wu,low=True):         # extreme weighted average of v, weights in a box
    o=np.argsort(v) if low else np.argsort(-v); v,wl,wu=v[o],wl[o],wu[o]; best=None
    for k in range(len(v)+1):
        w=np.r_[wu[:k],wl[k:]]; 
        if w.sum()>0: x=(w@v)/w.sum(); best=x if best is None else (min(best,x) if low else max(best,x))
    return best
def drops(s):
    n,T=s.n,s.T; lo=[];hi=[]
    for t in range(T-1):
        Kl,Ku=1.2-s.du[t+1],1.2-s.dl[t+1]; a,b=psibox(s,Kl,Ku,s.kl[t+1],s.ku[t+1]); vl=np.maximum(s.G@s.pl[t],s.kl[t]*s.pl[t]/(1.2-s.dl[t])); vu=np.minimum(s.G@s.pu[t],s.ku[t]*s.pu[t]/(1.2-s.du[t])); lo.append(s.a*wavg(vl,a*s.pl[t],b*s.pu[t])); hi.append(s.a*wavg(vu,a*s.pl[t],b*s.pu[t],False))
    return np.array(lo),np.array(hi)
def loop(nm,kap,U,L=None,rounds=6,procs=5,lim=1e9,log=True):
    global W; s=C2(nm,L); n,T=s.n,s.T; t0=time.time(); s.kl=np.full(T,kap); s.ku=np.minimum(U+s.a*2./n*np.arange(T-1,-1,-1),1.2*s.rho); hist=[]
    for rd in range(rounds):
        W=s; s.build(); f=s.slack(); hist.append(f); lo,hi=drops(s)
        for t in range(T-2,-1,-1): s.kl[t]=max(s.kl[t],s.kl[t+1]+lo[t]); s.ku[t]=min(s.ku[t],s.ku[t+1]+hi[t])
        if log: print('  %s kap %.5f round %d slack %s drop/step*n/a %.3f..%.3f box p %.3f d %.4f  %.0fs'%(nm,kap,rd,None if f is None else round(f,5),lo.min()*n/s.a,hi.max()*n/s.a,(s.pu-s.pl).mean()*n,(s.du-s.dl).mean(),time.time()-t0),flush=True)
        if f is None or f<0: return True,s,hist
        if time.time()-t0>lim: break
        s.build(); W=s; J=[(t,i,'p') for t in range(T) for i in range(n)]+[(t,i,'d') for t in range(T) for i in range(n)]
        with mp.get_context('fork').Pool(procs) as pool: res=pool.map(job,J,chunksize=8)
        for (t,i,kd),o in res:
            if o is None: return True,s,hist
            l,h=o
            if kd=='p': s.pl[t,i]=max(s.pl[t,i],l/n-1e-9); s.pu[t,i]=min(s.pu[t,i],h/n+1e-9)
            else: s.dl[t,i]=max(s.dl[t,i],l*s.sd-1e-9); s.du[t,i]=min(s.du[t,i],h*s.sd+1e-9)
        if rd>=3 and hist[-1] is not None and abs(hist[-1]-hist[-2])<1e-4 and hist[-1]>.02: break
    return False,s,hist
if __name__=='__main__':
    nm=sys.argv[1]; kap=float(sys.argv[2]); U=float(sys.argv[3]); L=int(sys.argv[4]) or None; ok,s,h=loop(nm,kap,U,L,int(sys.argv[5]),int(sys.argv[6]),float(sys.argv[7])); print(nm,'k_T <',kap,'PROVED' if ok else 'not proved',flush=True)
