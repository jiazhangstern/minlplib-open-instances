"""turn a 0/1 design into a full original point: sigma = b*A'u, t=|sigma|^2; elements off: all zero. python toposol.py NAME design.npy"""
import sys; sys.path[:0]=['work','.']
from topo2 import *; from scipy.sparse.linalg import splu
def make(nm,b):
    P,el,dof,A,f,vol,chk=ext(nm); n=len(f); on=np.nonzero(b)[0]; act=np.unique(np.concatenate([dof[e] for e in on])); assert not f[np.setdiff1d(np.arange(n),act)].any(); ps=-np.ones(n,int); ps[act]=range(len(act)); R=[];C=[];V=[]
    for e in on: K=A[e]@A[e].T; d=ps[dof[e]]; k=len(d); R+=list(np.repeat(d,k)); C+=list(np.tile(d,k)); V+=list(K.ravel())
    K=sparse.csc_matrix((V,(R,C)),shape=(len(act),)*2); lu=splu(K); u=np.zeros(n); u[act]=lu.solve(f[act])
    for _ in range(3): u[act]+=lu.solve(f[act]-K@u[act])
    x=[0.]*P.n
    for e in on:
        t,q=el[e]; s=A[e].T@u[dof[e]]
        for j,v in zip(q,s): x[j]=float(v)
        x[t]=math.fsum(v*v for v in x[q[0]:q[0]+0]+[x[j] for j in q]); x[P.int[e]]=1.
    return P,x,f@u
if __name__=='__main__':
    nm=sys.argv[1]; b=np.load(sys.argv[2]); P,x,c=make(nm,b); o,v=objective(P,x),violation(P,x); print(nm,'compliance',c,'objective',o,'viol',v,'sum',b.sum())
    if v<=1e-9:
        with open('work/sol/%s.sol'%nm,'w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
