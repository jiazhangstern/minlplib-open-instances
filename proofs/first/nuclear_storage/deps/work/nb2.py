"""burn-up bound for nuclear10b/14/25/49.  k_T <= [Kf - (al/2)((T-1)/nf - f)]/min_P sum P_i^2/(GP)_i ,  0<=P<=f, sum P=1"""
import sys,pickle; sys.path[:0]=['work','.']
import numpy as np, scipy.sparse as sp, clarabel
NF={'nuclear10b':13,'nuclear14a':6,'nuclear25':5,'nuclear49':7}
def load(nm):
    D=pickle.load(open('work/nuc/%s.pkl'%nm,'rb')); G=np.array([[float(v) for v in r] for r in D['G']]); assert set(np.array(D['w'],float))=={1.}; return D,G,D['n'],D['T'],float(D['alpha']),float(D['f'])
def hmin(G,f,extra=None):
    """min sum s, s_i (GP)_i >= P_i^2"""
    n=len(G); I=sp.identity(n); O=sp.csc_matrix((n,n)); rows=[sp.hstack([sp.csc_matrix(np.ones((1,n))),sp.csc_matrix((1,n))]),sp.hstack([I,O]),sp.hstack([-I,O])]; b=[np.ones(1),np.full(n,f),np.zeros(n)]; cones=[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(2*n)]
    # (s+g, 2P, s-g) in SOC
    A=sp.lil_matrix((3*n,2*n)); 
    for i in range(n):
        for j in np.flatnonzero(G[i]): A[3*i,j]=-G[i,j]; A[3*i+2,j]=G[i,j]
        A[3*i,n+i]=-1; A[3*i+1,i]=-2; A[3*i+2,n+i]=-1
    rows.append(A); b.append(np.zeros(3*n)); cones+=[clarabel.SecondOrderConeT(3)]*n
    s=clarabel.DefaultSettings(); s.verbose=False; r=clarabel.DefaultSolver(sp.csc_matrix((2*n,2*n)),np.r_[np.zeros(n),np.ones(n)],sp.vstack(rows).tocsc(),np.concatenate(b),cones,s).solve(); x=np.array(r.x); return x[:n],x[n:].sum(),r.status
if __name__=='__main__':
    best={'nuclear10b':1.1765341,'nuclear14a':1.1297097,'nuclear25':1.1207143,'nuclear49':1.1514929}; old={'nuclear10b':1.779788,'nuclear14a':1.19283,'nuclear25':1.195168,'nuclear49':1.198125}
    for nm,nf in NF.items():
        D,G,n,T,al,f=load(nm); P,h,st=hmin(G,f); num=1.2-al/2*((T-1)/nf-f); print('%s h_min %.6f numerator %.6f bound k<=%.6f  best %.6f gap %.3f%% (old bound %.4f)'%(nm,h,num,num/h,best[nm],100*(num/h/best[nm]-1),old[nm]),'nodes at cap',(P>f-1e-6).sum(),'zero',(P<1e-7).sum(),st,flush=True)
