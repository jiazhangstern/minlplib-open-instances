import numpy as np; from scipy.sparse.csgraph import reverse_cuthill_mckee; from scipy import sparse
d=np.load('work/zr.npz'); Ks=d['Ks']; f=d['f']; n=len(f); S=(abs(Ks).sum(0)>1e-14); p=reverse_cuthill_mckee(sparse.csr_matrix(S),symmetric_mode=True); Ks=Ks[:,p][:,:,p]; f=f[p]; dofs=[np.where(abs(K).sum(0)>1e-14)[0] for K in Ks]; bw=max(x.max()-x.min() for x in dofs); print('half bandwidth',bw,'dofs per element',sorted({len(x) for x in dofs}))
with open('work/zr.txt','w') as g:
    g.write('%d %d %d\n'%(len(Ks),n,bw)); g.write(' '.join('%.17g'%v for v in f)+'\n')
    for K,x in zip(Ks,dofs): g.write('%d '%len(x)+' '.join(map(str,x))+'\n'+' '.join('%.17g'%v for v in K[np.ix_(x,x)].ravel())+'\n')
    g.write(' '.join(map(str,d['b0']))+'\n')
