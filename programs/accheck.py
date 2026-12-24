"""independent check: every level certificate must lie below f at random, structured and locally optimised spin vectors"""
import sys; import numpy as np; nm=sys.argv[1]; L=open(sys.argv[2] if len(sys.argv)>2 else 'runs/accerts_%s.txt'%nm).read().split('\n'); N,UB,T,nL=map(int,L[0].split()); p=2+T
G=[l.split() for l in open('autocorr/%s.txt'%nm).read().split('\n')[1:] if l.strip()]; f=[(int(q[0]),[int(x) for x in q[2:]]) for q in G]
def val(T,S):
    v=np.zeros(len(S)); 
    for c,t in T: v+=c*(S[:,t].prod(axis=1) if t else 1.)
    return v
rng=np.random.default_rng(5); S=rng.choice([-1.,1.],(3000,N)); 
W=S[:60].copy(); fv=val(f,W)
for sweep in range(3):
    for i in rng.permutation(N): X=W.copy(); X[:,i]*=-1; g=val(f,X); k=g<fv; W[k]=X[k]; fv[k]=g[k]
S=np.vstack([S,W]); fs=val(f,S); A=S*np.where(np.arange(N)%2,-1,1); print(nm,'symmetry errors',abs(val(f,A)-fs).max(),abs(val(f,S[:,::-1])-fs).max(),'lowest sampled',fs.min(),'UB',UB)
for l in range(nL):
    m,g,n=L[p].split(); n=int(n); q=[L[p+1+i].split() for i in range(n)]; p+=n+1; v=float(g)+val([(float(r[1]),[int(x) for x in r[2:]]) for r in q],S); print('  level',m,'terms',n,'smallest f - certificate %.4f'%(fs-v).min(),'at the good points %.1f'%(fs-v)[-60:].min())
