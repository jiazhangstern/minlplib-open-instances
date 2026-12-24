"""soundness test of the coded relaxation: real points (best patterns and random patterns) must satisfy all rows and cones for kappa = their own k_T"""
from nucpt import *; from nucobbt import C2; import nuccone
C=(1.25,1.1,1.,.9,.8,.7,.6,.5,.4,.3,.2,.1); nm,m,nr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nuccone.fresh=lambda _:m
A,n,T,a=data(nm); a=abs(list(a)[0]); G=A['G']; L=open('runs/nucsa_%s.txt'%nm).read().strip().split('\n'); pr0=[int(v) for v in L[n+1].split()]; e0=np.array([float(v) for v in L[n+2].split()]) if len(L)>n+2 else np.zeros(n); rng=np.random.default_rng(3)
s=C2(nm,None,C); s.m=m; worst=[]
for r in range(nr+1):
    if r==0: pr,e=pr0,e0
    else:
        o=rng.permutation(n); pr=[-1]*n; e=np.zeros(n); heads=list(o[:m])
        for i in o[m:]: c=rng.integers(m); pr[i]=int(heads[c]); heads[c]=i
    K,p,k=equil(G,a,T,pr,e,it=200)
    if r and p.max()*n>2: s.pu=np.full((T,n),p.max()*1.0000001)      # random patterns break the power cap: widen the box for the test
    else: s.pu=np.full((T,n),2./n)
    d=1.2-K; s.kl=np.full(T,k[-1]*(1-1e-12)); s.ku=np.full(T,1.2*s.rho*(1+1e-9)); s.build(); sd=s.sd; F=[]
    for c in C:
        cp=c*s.AA/m
        for t in range(T-1): F.append(np.minimum(cp*p[t],d[t]*p[t]+a/2*p[t]**2)*n/sd)
    x=np.concatenate([d[0]/sd,(p*n).ravel(),(d*p*n/sd).ravel(),np.concatenate(F),[0.]]); z=s.b-s.M@x; o_=0; bad=0.
    for c in s.cones:
        q=c.dim if hasattr(c,'dim') else None; t=type(c).__name__
        if t.startswith('Zero'): bad=max(bad,np.abs(z[o_:o_+q]).max()); o_+=q
        elif t.startswith('Nonneg'): bad=max(bad,-z[o_:o_+q].min()); o_+=q
        else: bad=max(bad,np.hypot(z[o_+1],z[o_+2])-z[o_]); o_+=3
    worst.append((bad,round(float(k[-1]),5)))
print(nm,'points tested',len(worst),'largest violation of any row or cone %.2e'%max(w[0] for w in worst),'best pattern %.2e at k_T %.6f'%worst[0],'k range of random patterns',min(w[1] for w in worst[1:]),max(w[1] for w in worst[1:]))
