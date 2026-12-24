"""arki0017 Lagrangian bound: prices on all rows that link columns; each column j: min over total Y_j (1-D) of g_j(Y)+h_j(Y), h concave (min over the simplex of affine functions of Y), g convex."""
from sam2 import *; from ipo import Loc
import scipy.sparse as sp
def mult():
    f='runs/op/sam_lam.npz'
    if os.path.exists(f): z=np.load(f); return z['x'],z['lam']
    L=Loc(P,tol=1e-11,it=500,cpu=300); r=L.S(x0=np.array(X,float),lbx=P.lb,ubx=P.ub,lbg=P.cl,ubg=P.cu); x=np.array(r['x']).ravel(); lam=np.array(r['lam_g']).ravel(); print('ipopt',L.S.stats()['return_status'],objective(P,x),violation(P,x)); np.savez(f,x=x,lam=lam); return x,lam
def setup():
    Mc=M.tocsc(); own={}; e2r=collections.defaultdict(list)
    return Mc
import collections
if __name__=='__main__':
    x,lam=mult(); print('objective at the point',obj(x),objective(P,x)); lk=lam[LK]; lb_=lam[bl]   # f + lam.g stationary
    # stationarity: df/dv + M' lk + (products) lb_
    w=np.asarray(M.T@lk).ravel(); w[T]+=-lb_; print('stationarity wrt T (should vanish unless at a bound): max',np.abs(w[T]).max())
    kinds=collections.Counter()
    for r in range(len(LK)):
        j=M.indices[M.indptr[r]:M.indptr[r+1]]; s=('T' if np.isin(j,T).any() else '')+('A' if np.isin(j,A).any() else '')+('e' if np.isin(j,S).any() else '')+('w' if np.isin(j,J).any() and not np.isin(j,A).any() else '')+('o' if (~np.isin(j,np.r_[T,A,S,J])).any() else ''); kinds[s]+=1
    print(kinds)
