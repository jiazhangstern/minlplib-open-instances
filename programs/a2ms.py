"""arki0002: many local solves from random starts and from perturbations of the best point"""
import sys; seed=int(sys.argv[1]); T=float(sys.argv[2]); sys.argv=['x']; from kkt import *
P=read('arki0002'); B=np.load('runs/better_arki0002.npy'); z,f,g,cv=build(P); S=ca.nlpsol('S','ipopt',dict(x=z,f=f,g=ca.vertcat(*g)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.max_iter':250,'ipopt.tol':1e-9,'ipopt.bound_relax_factor':0})
rng=np.random.default_rng(seed); bd=[j for j in range(P.n) if P.lb[j]>-1e19]; lb=np.array(P.lb,float); ub=np.array(P.ub,float); t0=time.time(); best=objective(P,B); vals=[]
while time.time()-t0<T:
    x=B.copy(); m=rng.random()
    if m<.4: x[bd]=lb[bd]+(ub[bd]-lb[bd])*rng.random(len(bd))
    else:
        q=rng.random(len(bd))<rng.choice([.05,.15,.3]); jj=np.array(bd)[q]; x[jj]=lb[jj]+(ub[jj]-lb[jj])*rng.random(len(jj))
    r=S(x0=x,lbx=P.lb,ubx=P.ub,lbg=P.cl,ubg=P.cu); y=np.array(r['x']).ravel(); v=objective(P,y)
    if violation(P,y)<1e-8: vals.append((round(v,6),m<.4))
    if violation(P,y)<1e-9 and v<best-1e-9: best=v; B=y; np.save('runs/a2_%d.npy'%seed,y)
print('seed',seed,'solves',len(vals),'best',best,'lowest random starts',sorted(v for v,r in vals if r)[:4],'lowest perturbed',sorted(v for v,r in vals if not r)[:4])
