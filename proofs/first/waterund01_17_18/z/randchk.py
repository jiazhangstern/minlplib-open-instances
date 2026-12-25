"""python z/randchk.py name count seed : random feasible points of the original model (Ipopt, random linear objectives and starts) are put into every row of the tracer relaxation; none may violate a row or cost less than the bound"""
import sys; from wtg import *; import casadi as ca
nm,cnt,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); N=Net(nm); P=N.P; rng=np.random.default_rng(seed); z=ca.MX.sym('z',P.n); c=ca.MX.sym('c',P.n); g=[]
for k in range(P.m):
    e=0
    for t,v in full_poly(P,k).items():
        q=v
        for j in t: q=q*z[j]
        e=e+q
    g.append(e)
S=ca.nlpsol('S','ipopt',dict(x=z,p=c,f=ca.dot(c,z),g=ca.vertcat(*g)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.max_iter':500,'ipopt.tol':1e-10,'ipopt.bound_relax_factor':0})
cost=np.array([float(dict(P.g).get(j,0)) for j in range(P.n)]); X0=N.X.copy(); big=np.maximum(X0,10.); ok=0; lo=9e99; wr=-9e99; wb=-9e99; nc=0; t0=time.time()
for it in range(cnt):
    r=S(x0=X0*rng.random(P.n)*2+big*rng.random(P.n)*rng.choice([0,.3,1.]),p=cost*rng.choice([1.,.2,0.])+.3*rng.normal(size=P.n)*rng.choice([0,.1,1.]),lbx=P.lb,ubx=np.minimum(P.ub,1000.),lbg=P.cl,ubg=P.cu); x=np.maximum(np.array(r['x']).ravel(),0)
    if violation(P,x)>1e-7 or min(x[F] for F in N.Fv)<1e-3: continue
    N.X=x; m=build(N,True); ok+=1; wr=max(wr,m.chk[0]); wb=max(wb,m.chk[1]); lo=min(lo,objective(P,x)); nc+=objective(P,x)>1.001*N.UB
    if time.time()-t0>50: break
print(nm,'feasible points',ok,'of them clearly dearer than the best',nc,'cheapest %.8f'%lo,'worst row (relative) %.1e'%wr,'outside ranges %.1e'%wb)
