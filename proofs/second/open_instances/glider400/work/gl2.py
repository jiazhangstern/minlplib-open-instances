import sys; sys.path[:0]=['work','.']
from gl import *
N,seed,T=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); rng=np.random.default_rng(seed); t0=time.time(); run=nlp(N,cpu=20.); best=-1; M=N+1; srcs=[(int(f.split('_')[1]),f) for f in ('gl_100_2.npz','gl_200_2.npz','gl_400_1.npz')]; from collections import Counter; C=Counter(); fn='work/gx_%d_%d.npz'%(N,seed)
while time.time()-t0<T:
    n,f=srcs[rng.integers(0,2 if N>200 else 1) if rng.random()<.8 else rng.integers(0,3)]; z=np.load('work/'+f)['z']; B=[z[k*(n+1):(k+1)*(n+1)] for k in range(5)]; seqs=list(range(n+1))
    while len(seqs)<M:       # repeat a block of even length somewhere
        L=2*rng.integers(1,1+min(len(seqs)//2-1,(M-len(seqs))//2)) if rng.random()<.5 else 2; p=rng.integers(1,len(seqs)-L) if len(seqs)-L>1 else 1; r=1 if L>2 else rng.integers(1,1+(M-len(seqs))//2); seqs=seqs[:p]+seqs[p:p+L]*r+seqs[p:]
        if len(seqs)>M: seqs=seqs[:M-0]
    while len(seqs)>M: p=rng.integers(1,len(seqs)-3); del seqs[p:p+2]
    s=np.array(seqs); u,v,c=[B[k][s] for k in (2,3,4)]; h=z[-1]*np.exp(.2*rng.normal()); x=np.r_[0,np.cumsum((u[1:]+u[:-1])/2)]*h*.01; y=np.maximum(0,.1+np.r_[0,np.cumsum((v[1:]+v[:-1])/2)]*h*.01); z,o,vi,st=run(np.r_[x,y,u,v,c,h])
    if vi<1e-8: C[round(o)]+=1
    if vi<1e-8 and o>best+1e-3: best=o; np.savez(fn,z=z,o=o); print(N,seed,'best %.3f h %.2f %.0fs'%(o,z[-1]*100,time.time()-t0),flush=True)
print(N,seed,'values',sorted(C.items(),reverse=True)[:8])
