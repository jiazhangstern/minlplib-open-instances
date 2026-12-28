"""ipell.py start.sol out.npy : ipopt (casadi) on the original kall_ellipsoids_tc05a model from a given point"""
import sys; from nl import *; import casadi as ca
nm='kall_ellipsoids_tc05a'; P=read(nm); n=P.n; d=dict(l.split()[:2] for l in open(sys.argv[1])); x0=np.array([float(d.get(P.vn[j],0)) for j in range(n)]); print('start',objective(P,x0),violation(P,x0))
def cv(e,X):
    o=e[0]
    if o=='n': return float(e[1])
    if o=='v': return X[e[1]] if e[1]<n else cv(P.ce[e[1]-n],X)
    a=[cv(b,X) for b in e[1:]]
    if o=='+': return sum(a)
    if o=='-': return a[0]-a[1]
    if o=='*': return a[0]*a[1]
    if o=='/': return a[0]/a[1]
    if o=='^': return a[0]**a[1]
    if o=='neg': return -a[0]
    raise Exception(o)
X=ca.MX.sym('x',n); xs=ca.vertsplit(X); g=ca.vertcat(*[(cv(P.con[k],xs) if P.con[k] else 0)+sum(c*xs[j] for j,c in P.J[k].items() if c) for k in range(P.m)]); f=sum(c*xs[j] for j,c in P.g.items())
S=ca.nlpsol('s','ipopt',dict(x=X,f=f,g=g),{'ipopt.print_level':0,'print_time':0,'ipopt.max_iter':3000,'ipopt.tol':1e-11,'ipopt.constr_viol_tol':1e-12,'ipopt.mu_init':1e-4,'ipopt.bound_relax_factor':0,'ipopt.honor_original_bounds':'yes'})
r=S(x0=x0,lbx=P.lb,ubx=P.ub,lbg=P.cl,ubg=P.cu); x=np.array(r['x']).ravel(); print(S.stats()['return_status'],'objective %.10f'%objective(P,x),'violation %.2e'%violation(P,x),'box',x[255:258]); np.save(sys.argv[2],x)
