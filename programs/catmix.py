"""catmix: x_{k+1}=x_k+h/2(A(u_k)x_k+A(u_{k+1})x_{k+1}), maximise 1-x1_N-x2_N i.e. obj=-1+x1_N+x2_N (min).
Backward value function V_k(x,u) with z=(I+h/2 A(u_k))x_k as state: z_{k+1}=M(u)z_k, M(u)=(I+h/2A(u))(I-h/2A(u))^{-1}, last step uses (I-h/2A)^{-1} only.
V_k(z)=min_u V_{k+1}(M(u)z) is a min of linear functions of z -> concave & 1-homogeneous; with z>=0, chord interpolation in s=z2/(z1+z2) is a LOWER bound."""
from ledger import *; import numba as nb
def parse(nm):
    P=read(nm); cs=[]; hs=set()
    for k in range(P.m):
        p=full_poly(P,k); assert P.cl[k]==P.cu[k]==0; cs.append(p)
    N=P.m//2; assert P.n==3*(N+1)
    u=list(range(N+1)); x1=list(range(N+1,2*N+2)); x2=list(range(2*N+2,3*N+3)); h=None
    for p in cs:
        for t,c in p.items():
            if len(t)==2 and abs(c) not in hs: hs.add(abs(c))
    b=min(hs); h=2*b                                        # coefficients h/2, 10h/2, 9h/2
    def eq(p,q,sg): return all(abs(p.get(t,0)-sg*q.get(t,0))<1e-15 for t in set(p)|set(q))
    for k in range(N):
        a=x1[k],x2[k],u[k]; d=x1[k+1],x2[k+1],u[k+1]; S=lambda i,j:tuple(sorted((i,j)))
        q={(d[0],):1.,(a[0],):-1.}
        for (p1,p2,uu) in (a,d): q[S(uu,p2)]=q.get(S(uu,p2),0)-10*b; q[S(uu,p1)]=b
        assert eq(cs[k],q,1.) ,(cs[k],q)
        q={(d[1],):1.,(a[1],):-1.}
        for (p1,p2,uu) in (a,d): q[S(uu,p1)]=-b; q[S(uu,p2)]=10*b-b; q[(p2,)]=q[(p2,)]+b
        assert eq(cs[N+k],q,1.),(cs[N+k],q)
    o=full_poly(P); assert {k:v for k,v in o.items() if v}=={():-1.,(x1[N],):1.,(x2[N],):1.} and P.lb[x1[0]]==P.ub[x1[0]]==1 and P.lb[x2[0]]==P.ub[x2[0]]==0
    assert all(P.lb[j]==0 and P.ub[j]==1 for j in u)
    return P,N,b
# A(u)x = (u(10x2-x1), u(x1-10x2)-(1-u)x2) = [[-u,10u],[u,-(1+9u)]]
if __name__=='__main__':
    for nm in ['catmix100','catmix200','catmix400','catmix800']: P,N,b=parse(nm); print(nm,'structure verified, N',N,'h/2',b)
@nb.njit(parallel=True,cache=True)
def step(V,ds,b,nu,first):
    """returns lower bounds at grid s_i of min_u V(M(u) z), z=(1-s,s); first: min_u 1'(I-bA)^{-1}z. nan if an image leaves the grid"""
    n=V.shape[0]; W=np.empty(n)
    for i in nb.prange(n):
        s=i*ds; z1=1-s; z2=s; best=1e300
        for k in range(nu+1):
            u=k/nu; a=1+b*u; bb=-10*b*u; c=-b*u; d=1+b*(1+9*u); D=a*d-bb*c
            y1=(d*z1-bb*z2)/D; y2=(-c*z1+a*z2)/D
            if first: v=y1+y2
            else:
                m1=2*y1-z1; m2=2*y2-z2; t=m1+m2; q=m2/t/ds; j=int(q)
                if j<0 or j>=n-1: best=np.nan; break
                f=q-j; v=t*(V[j]*(1-f)+V[j+1]*f)
            if v<best: best=v
        W[i]=best
    return W
def bound(nm,n,nu):
    P,N,b=parse(nm); smax=0.1; ds=smax/(n-1); corr=4*b*b*19*19/8/nu**2*1.0001
    V=step(np.zeros(n),ds,b,nu,True)-corr/2-1e-15          # R''=2b^2 RBRBR
    for k in range(N-1): V=step(V,ds,b,nu,False)-corr-1e-15; assert not np.isnan(V).any()
    # x_0=(1,0): z_0=(1-b u0, b u0) linear in u0, V concave -> minimum at u0 in {0,1}
    r=[]
    for u in (0.,1.):
        z1,z2=1-b*u,b*u; q=z2/ds; j=int(q); f=q-j; r.append((z1+z2)*(V[j]*(1-f)+V[j+1]*f))
    return P,-1+min(r)-1e-12
def run(nm,n=20001,nu=1000):
    import time; t=time.time(); P,lb=bound(nm,n,nu); S=readsol(nm); x=min((solx(P,d) for d in S.values() if violation(P,solx(P,d))<1e-8),key=lambda x:objective(P,x),default=None)
    r=rec(nm,lb,'rigorous','dynamic programming on the ratio state; concavity gives a one-sided interpolation error, control sampling error bounded explicitly',x=np.array(x) if x is not None else None); 
    print(nm,'dual %.10f'%lb,'listed',r['listed_dual'],r['listed_primal'],'checked primal',r.get('new_primal'),r.get('viol'),'gap %.2e'%r['relgap'],'%.0fs'%(time.time()-t),flush=True)
if __name__=='__main__':
    nb.set_num_threads(4); run('catmix100',20001,1000); run('catmix200',20001,700); run('catmix400',20001,400); run('catmix800',20001,250)
