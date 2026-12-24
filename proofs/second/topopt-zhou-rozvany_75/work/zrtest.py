"""independent test of the bound used in zrbb: for random partial fixings, random multipliers and random completions, D(u) <= c(b); c(b) from the model's own rows via least squares"""
import numpy as np,time; d=np.load('work/zr.npz'); A,f,off,Ks=d['A'],d['f'],d['off'],d['Ks']; E=100; V=75; b0=d['b0']; rng=np.random.default_rng(5); t0=time.time(); n=0; mn=1e9; lo=1e9; bs='1011011011011011011011011011011011011011011011011011011011011011011011011011111111111111111111111111'; bstar=np.array([int(c) for c in bs])
def comp(b):      # min |sigma|^2 s.t. A_b sigma = f through the pseudo-inverse of A restricted to active stresses
    J=np.concatenate([np.arange(off[i],off[i+1]) for i in range(E) if b[i]]); s,r,_,_=np.linalg.lstsq(A[:,J],f,rcond=None); return s@s if np.abs(A[:,J]@s-f).max()<1e-8 else np.inf
print('c(best)',comp(bstar),'c(listed)',comp(b0))
while time.time()-t0<50:
    base=bstar if rng.random()<.6 else b0; b=base.copy()
    for _ in range(int(rng.integers(0,6))):
        i=rng.choice(np.nonzero(b)[0]); j=rng.choice(np.nonzero(b==0)[0]); b[i]=0; b[j]=1
    c=comp(b); s=np.full(E,-1); fx=rng.random(E)<rng.random(); s[fx]=b[fx]; x=np.where(s==1,1,np.where(s==0,1e-7,.5+.5*rng.random(E)*(b if rng.random()<.5 else 1)+1e-3)); u=np.linalg.solve(np.tensordot(x,Ks,1),f); u*=1+.05*rng.normal(); q=np.einsum('i,eij,j->e',u,Ks,u); rem=V-(s==1).sum(); D=(f@u)**2/(q[s==1].sum()+np.sort(q[s<0])[::-1][:rem].sum()); n+=1; mn=min(mn,(c-D)/D); lo=min(lo,c)
print('tests',n,'smallest (true-bound)/bound',mn,'best true value seen',lo)
