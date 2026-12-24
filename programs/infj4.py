from infj3 import *
def cert2(D,S,z,lo,hi,verbose=False):
    """fixed scaling: -H(z+s d) = H0 + s*lin + s^2*rem entrywise; returns lambda - r1/3 - r2/6 (>=0 proves f(x) <= f(z)+grad.(x-z) on the box)"""
    ST[:]=S; Bx_.lo=np.minimum(lo-z,0); Bx_.hi=np.maximum(hi-z,0); o=[k for k in range(nz) if k not in D]; Bx_.lo[o]=0; Bx_.hi[o]=0; h=-hess(z); D=np.array(D); ii=np.ix_(D,D); H0=h.v[ii]; d=1/np.sqrt(np.abs(np.diag(H0))); q=lambda A:d[:,None]*np.maximum(A,A.T)*d
    lam=np.linalg.eigvalsh(q(H0))[0]; R1=q(Ls(h.g[ii])); R2=q(h.r[ii]); r1=np.linalg.norm(R1,2); r2=np.linalg.norm(R2,2); tot=np.linalg.eigvalsh(q(H0))[0]-np.linalg.norm(R1/3+R2/6,2)
    cert2.last=R1/3+R2/6
    if verbose: print('  eigenvalue %.3f first-order %.3f remainder %.3f -> test %.3f'%(lam,r1,r2,tot),'largest remainder rows',[(reps[D[a]],round(R2[a].sum(),2)) for a in np.argsort(-R2.sum(1))[:5]])
    return tot
if __name__=='__main__':
    for sh in (1.,.85,.7,.5): print('category 1 scale',sh); cert2(D1,S1,Xs,Xs+(l-Xs)*sh,Xs+(u-Xs)*sh,True)
    for sh in (.5,.25,.15): print('category 2 scale',sh); cert2(D2,S2,Xs,Xs+(l-Xs)*sh,Xs+(u-Xs)*sh,True)
