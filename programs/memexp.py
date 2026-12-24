import numpy as np, sys; from memlp import *; from numpy.polynomial import chebyshev as Ch
z=np.load('runs/memb_psi%s.npz'%(sys.argv[1] if len(sys.argv)>1 else '')); du,ds=int(z['du']),int(z['ds']); cs=z['cs']; L=['%.17g '*11%(PUMP,L5,AM,BM,CF,TC,U0,U1,S0_,S1,float(z['beta']))+'%d %d %d'%(du,ds,len(cs)+1)]
for c in cs:
    c=c.reshape(du+1,ds+1); A=np.zeros_like(c)
    Tx=[np.r_[Ch.cheb2poly(np.eye(du+1)[i]),np.zeros(du+1)][:du+1] for i in range(du+1)]; Ty=[np.r_[Ch.cheb2poly(np.eye(ds+1)[j]),np.zeros(ds+1)][:ds+1] for j in range(ds+1)]
    for i in range(du+1):
        for j in range(ds+1): A+=c[i,j]*np.outer(Tx[i],Ty[j])
    L.append(' '.join('%.17g'%v for v in A.ravel()))
open('runs/memb%s.psi'%(sys.argv[1] if len(sys.argv)>1 else ''),'w').write('\n'.join(L)); print('exported beta total',BASE+float(z['beta']),'safe',float(z['val']))
