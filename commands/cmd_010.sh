# recorded: catmix100, catmix200, catmix400, catmix800
cd . && cat >> catmix.py <<'EOF'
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
    r=rec(nm,lb,'rigorous','dynamic programming on the ratio state; concavity gives a one-sided interpolation error, control sampling error bounded explicitly',x=np.array(x) if x is not None else None); r['optimal']=r['relgap']<1e-4; json.dump(r,open(RES+nm+'.json','w'),indent=1)
    print(nm,'dual %.10f'%lb,'listed',r['listed_dual'],r['listed_primal'],'checked primal',r.get('new_primal'),r.get('viol'),'gap %.2e'%r['relgap'],'%.0fs'%(time.time()-t),flush=True)
if __name__=='__main__':
    nb.set_num_threads(4); run('catmix100',20001,1000); run('catmix200',20001,700); run('catmix400',20001,400); run('catmix800',20001,250)
EOF
.venv/bin/python catmix.py; cat runs/big_soc.log | cut -c1-230
