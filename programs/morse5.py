"""5-atom Morse (rho=3) lower bound.  Any 5 points in R^3 have lam!=0, sum lam=0 with sum_{i<j} lam_i lam_j d_ij^2=0.  For every mu:  E>= sum_{i<j} phi(mu lam_i lam_j), phi(t)=min_{s in [s0,s1]} V(s)+t s.
[s0,s1]: in a configuration with E<=target every pair has V<=target+9.  Numerical look at how tight this is before building the full search."""
import numpy as np; from scipy.optimize import minimize
rho=3.; V=lambda s:(1-np.exp(rho*(1-np.sqrt(s))))**2-1
def E(x): p=x.reshape(-1,3); i,j=np.triu_indices(len(p),1); return V(((p[i]-p[j])**2).sum(1)).sum()
rng=np.random.default_rng(1); 
for n in (4,5,6): 
    b=min((minimize(E,rng.normal(size=3*n)*.6,method='BFGS') for _ in range(40)),key=lambda r:r.fun); print(n,'best cluster',b.fun)
    if n==5: best=b
Eb=best.fun; w=-(Eb+9); r=np.sqrt(1-w); s0=(1-np.log(1+r)/rho)**2; s1=(1-np.log(1-r)/rho)**2; print('pair box s in',s0,s1)
S=np.linspace(s0,s1,4001); VS=V(S); i,j=np.triu_indices(5,1)
def g(lam):
    t=lam[i]*lam[j]; bestv=-9e9
    for sg in (1,-1):
        f=lambda m:(VS[None,:]+np.outer(m*sg*t,S)).min(1).sum(); lo,hi=0.,40.
        for _ in range(40):
            a=lo+(hi-lo)*.382; b=lo+(hi-lo)*.618
            if f(a)<f(b): lo=a
            else: hi=b
        bestv=max(bestv,f(.5*(lo+hi)))
    return bestv
p=best.x.reshape(-1,3); A=np.vstack([p.T,np.ones(5)]); lam=np.linalg.svd(A)[2][-1]; print('dependency at the optimum',lam,'relaxation there',g(lam),'distances',np.round(np.sort(np.sqrt(((p[i]-p[j])**2).sum(1))),4))
L=rng.normal(size=(3000,5)); L-=L.mean(1,keepdims=True); L/=np.linalg.norm(L,axis=1,keepdims=True); G=np.array([g(l) for l in L]); k=np.argsort(G)[:4]; print('min over random lam',G[k],np.round(L[k],3).tolist(),'needed',Eb)
