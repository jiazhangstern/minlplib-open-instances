"""cone relaxation of the nuclear reload problems.  Suppose k_T >= kap.  Then k_t >= kl_t (k falls every step).  For the true solution e_ti = d_ti p_ti satisfies
   (1.2 p_ti - e_ti)(G p_t)_i = k_t p_ti^2 >= kl_t p_ti^2   (rotated cone), d_t = d_1 + a sum p_s, d>=0, p<=2/n, sum p=1,
   chain: sum_t sum_i 2 a e_ti + a^2 p_ti^2 >= A^2/m.   Maximise the left side; if it is < A^2/m, then k_T < kap.   McCormick links e, d, p on given boxes."""
from nucsol import *; import clarabel,time; from scipy import sparse; from nucrel import fresh
class Cone:
    def __init__(s,nm,fix=True):
        A,n,T,a=data(nm); s.n,s.T,s.a,s.G,s.m=n,T,abs(list(a)[0]),A['G'],fresh(nm); s.AA=s.a*(T-1); s.nm=nm; s.rho=float(A['rho']); s.pu=np.full((T,n),2./n); s.pl=np.zeros((T,n)); s.dl=np.zeros((T,n)); s.du=np.full((T,n),min(1.2,s.AA)); 
        # variables scaled: P=n p, D=d/.05, E=n e/.05 ; order D1(n), P(T,n), E(T,n)
        s.sd=.05
    def solve(s,kl,obj=None,cut=None,mc=True):       # obj: None -> maximise chain left side; else vector c (minimise c.x) with the chain inequality as a constraint
        n,T,a,G,sd=s.n,s.T,s.a,s.G,s.sd; nv=n+2*n*T; P=lambda t,i:n+t*n+i; E=lambda t,i:n+n*T+t*n+i; r=[];c=[];v=[];b=[];k=0
        def row(d,rhs):
            nonlocal k
            for j,x in d.items(): r.append(k);c.append(j);v.append(x)
            b.append(rhs);k+=1
        for t in range(T): row({P(t,i):1. for i in range(n)},float(n))
        neq=k; e=a/(n*sd)
        dt=lambda t,i,x=1.:{i:x,**{P(u,i):x*e for u in range(t)}}
        def add(p,q):
            o=dict(p)
            for j,x in q.items(): o[j]=o.get(j,0.)+x
            return o
        pl,pu,dl,du=s.pl*n,s.pu*n,s.dl/sd,s.du/sd
        for t in range(T):
            for i in range(n):
                row({P(t,i):1.},pu[t,i]); row({P(t,i):-1.},-pl[t,i]); row(dt(t,i),du[t,i]); row(dt(t,i,-1.),-dl[t,i])
                row({P(t,i):1.,**{P(t,j):-1.2/kl[t]*G[i,j]+(1. if j==i else 0.) for j in np.nonzero(G[i])[0]}} if G[i,i] else {P(t,i):1.,**{P(t,j):-1.2/kl[t]*G[i,j] for j in np.nonzero(G[i])[0]}},0.)      # d>=0
                row({E(t,i):-1.},0.)
                if mc:
                    row(add({E(t,i):1.,P(t,i):-dl[t,i]},dt(t,i,-pu[t,i])),-dl[t,i]*pu[t,i]); row(add({E(t,i):1.,P(t,i):-du[t,i]},dt(t,i,-pl[t,i])),-du[t,i]*pl[t,i])
                    row(add({E(t,i):-1.,P(t,i):dl[t,i]},dt(t,i,pl[t,i])),dl[t,i]*pl[t,i]); row(add({E(t,i):-1.,P(t,i):du[t,i]},dt(t,i,pu[t,i])),du[t,i]*pu[t,i])
        # chain left side / (a sd /n): 2 E + a/(n sd) P^2, P^2<=(pl+pu)P-pl pu
        ch=np.zeros(nv); c0=0.
        for t in range(T-1):
            for i in range(n): ch[E(t,i)]+=2.; ch[P(t,i)]+=e*(pl[t,i]+pu[t,i]); c0-=e*pl[t,i]*pu[t,i]
        rhs=s.AA**2/s.m/(a*sd/n)
        if obj is not None: row({j:-x for j,x in enumerate(ch) if x},c0-rhs)
        nin=k-neq; cones=[clarabel.ZeroConeT(neq),clarabel.NonnegativeConeT(nin)]
        for t in range(T):                                  # (1.2P-sd E) (GP)_i >= kl P^2 :  || (2 sqrt(kl) P, u-w) || <= u+w
            for i in range(n):
                u={P(t,i):1.2,E(t,i):-sd}; w={P(t,j):G[i,j] for j in np.nonzero(G[i])[0]}
                row({j:-x for j,x in add(u,w).items()},0.); row({j:-x for j,x in add(u,{q:-x for q,x in w.items()}).items()},0.); row({P(t,i):-2*np.sqrt(kl[t])},0.); cones.append(clarabel.SecondOrderConeT(3))
        A=sparse.csc_matrix((v,(r,c)),shape=(k,nv)); q=-ch if obj is None else obj; st=clarabel.DefaultSettings(); st.verbose=False; st.max_threads=1
        z=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),q,A,np.array(b),cones,st).solve(); x=np.array(z.x); s.last=x
        if obj is None: return (-z.obj_val+c0)/rhs-1,str(z.status),x       # relative slack of the chain inequality
        return z.obj_val,str(z.status),x
def bis(C,klf,mc=True,lo=1.1,hi=1.2,it=11):
    for _ in range(it):
        mid=(lo+hi)/2; v,st,x=C.solve(klf(mid),mc=mc)
        if v<0: hi=mid
        else: lo=mid
    return hi
if __name__=='__main__':
    for nm in sys.argv[1:]:
        C=Cone(nm); T=C.T; t0=time.time(); v=C.solve(np.full(T,1.13)); print(nm,'one solve',v[:2],'%.2fs'%(time.time()-t0)); f0=lambda k:np.full(T,k); fd=lambda k:k+.0045*24/C.n*(T-1-np.arange(T))
        print('  bound with k_t>=k_T only',bis(C,f0),' with an assumed drop per step',bis(C,fd),flush=True)
        L=dict(nuclear14a=4,nuclear25a=5,nuclear49a=7)[nm]; cap=C.a*2./C.n                                                        # trajectory versions: at most L cycles
        for t in range(T): C.du[t]=np.minimum(C.du[t],cap*((L-1)*(T-1)+t))
        print('  with burn-up limits (trajectory versions): ',bis(C,f0),bis(C,fd),'%.0fs'%(time.time()-t0),flush=True)
