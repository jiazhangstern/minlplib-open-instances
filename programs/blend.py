"""blendgap: batch revenue = V*g(p), p = source shares, g(p)=4-0.2*Phi((14-m)/s)+0.3*(1-Phi((15-m)/s)), m=q.p, s=|p|.  With source prices pi: if g(p)<=pi.p for every share vector p, revenue <= 800*sum(pi).  Column generation for the best prices."""
import re,numpy as np,time,sys; from scipy.special import ndtr; from scipy.optimize import minimize,linprog
q=np.array([13.1,13.9,12.8,14.6,15.9,14.1])
def g(p): p=np.atleast_2d(p); m=p@q; s=np.sqrt((p*p).sum(1)); return 4-.2*ndtr((14-m)/s)+.3*ndtr((m-15)/s)
if __name__=='__main__':
    t=open('data/minlplib/x_gms/blendgap.gms').read(); i=t.index('Positive Variables'); pv=re.sub(r'\s+','',t[i:t.index(';',i)]); print('spreads declared nonnegative',all(re.search(r'\bx%d\b'%j,pv) for j in range(156,167)),'means',all(re.search(r'\bx%d\b'%j,pv) for j in range(145,156)),'amounts',all(re.search(r'\bx%d\b'%j,pv) for j in range(1,67)))
    E360=re.sub(r'\s+','',t[t.index('e360..'):t.index(';',t.index('e360..'))]); print(E360[-120:]); print('binary cost terms',len(re.findall(r'\+0\.01\*b',E360)))
    rng=np.random.default_rng(0); C=np.r_[np.eye(6),rng.dirichlet(np.ones(6),20000),rng.dirichlet(np.ones(6)*.2,20000)]
    def h(P): return g(P)
    for it in range(40):
        G=g(C); r=linprog(-G,A_ub=C.T,b_ub=np.full(6,800.),bounds=(0,None),method='highs'); pi=-r.ineqlin.marginals; sup=np.nonzero(r.x>1e-6)[0]; new=[]
        for k in range(60):
            p=rng.dirichlet(np.ones(6)*(.3 if k%2 else 1)) if k>=len(sup) else C[sup[k]]; s=minimize(lambda y:-(g(y)[0]-pi@y),p,method='SLSQP',bounds=[(0,1)]*6,constraints=[{'type':'eq','fun':lambda y:y.sum()-1}],options=dict(ftol=1e-15,maxiter=300)); y=np.maximum(s.x,0); y/=y.sum(); v=g(y)[0]-pi@y
            if v>1e-10: new.append((v,y))
        mx=max([v for v,_ in new],default=0.)
        if it%5==0 or mx<1e-9: print(it,'value',-r.fun,'bound',-r.fun+4800*mx,'violation %.2e'%mx,flush=True)
        if mx<1e-9: break
        C=np.r_[C[np.argsort(pi@C.T-G)[:3000]],C[sup],np.array([y for _,y in new])]
    print('prices',pi.tolist()); print('batches',[(round(r.x[k],2),np.round(C[k],4).tolist()) for k in sup]); np.save('runs/blend_pi.npy',pi)
