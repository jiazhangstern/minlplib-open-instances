"""Global-optimality test for continuous QCQPs: solve locally, then ask whether the Lagrangian with those multipliers is convex.  If yes the local point is the global optimum (bound = Lagrangian minimum over the box)."""
import sys,time,numpy as np,scipy.sparse as sp,scipy.sparse.linalg as sla; from nl import *; from show import full_poly,solx
nm=sys.argv[1]; P=read(nm); t0=time.time(); assert not P.int
def quad(k=None):
    p=full_poly(P,k) if k is not None else full_poly(P); return p
rows=[quad(k) for k in range(P.m)]; ob=quad(); assert all(len(t)<=2 for r in rows+[ob] for t in r); nq=sum(any(len(t)==2 for t in r) for r in rows)
I=[];J=[];V=[];c0=np.zeros(P.m)
import casadi as ca
def build(r): 
    i=[];j=[];v=[];c=0.;l={}
    for t,a in r.items():
        a=float(a)
        if len(t)==0: c=a
        elif len(t)==1: l[t[0]]=a
        else: i.append(t[0]); j.append(t[1]); v.append(a)
    return i,j,v,l,c
S=[build(r) for r in rows]; O=build(ob); print(nm,'n',P.n,'m',P.m,'quadratic rows',nq,'objective quadratic terms',len(O[2]),'read %.0fs'%(time.time()-t0),flush=True)
X=ca.SX.sym('x',P.n); ex=lambda s: sum((a*X[p]*X[q] for p,q,a in zip(s[0],s[1],s[2])),ca.SX(s[4]))+sum((a*X[p] for p,a in s[3].items()),ca.SX(0)); G=ca.vertcat(*[ex(s) for s in S]); sg=1 if P.sense=='min' else -1
sol=ca.nlpsol('s','ipopt',dict(x=X,f=sg*ex(O),g=G),{'ipopt.print_level':0,'print_time':0,'ipopt.tol':1e-9,'ipopt.max_iter':300,'ipopt.max_wall_time':60.,'ipopt.fixed_variable_treatment':'make_constraint'})
x0=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:sg*objective(P,x))); lb,ub=np.array(P.lb,float),np.array(P.ub,float); r=sol(x0=x0,lbx=lb,ubx=ub,lbg=np.array(P.cl,float),ubg=np.array(P.cu,float)); x=np.array(r['x']).ravel(); lam=np.array(r['lam_g']).ravel()
print('local optimum',sg*float(r['f']),'listed',objective(P,x0),sol.stats()['return_status'],'%.0fs'%(time.time()-t0),flush=True)
i=[];j=[];v=[]
def addq(s,w):
    for p,q,a in zip(s[0],s[1],s[2]): i.extend((p,q)); j.extend((q,p)); v.extend((w*a,w*a))      # Hessian
addq(O,sg); [addq(s,l) for s,l in zip(S,lam) if s[2] and l]
H=sp.csc_matrix((v,(i,j)),shape=(P.n,P.n)); act=np.unique(H.nonzero()[0]); fx=np.where(ub-lb<1e-12)[0]; act=np.setdiff1d(act,fx); Ha=H[act][:,act]; print('variables in the Hessian',len(act),'largest |entry| %.2e'%(abs(Ha).max() if len(act) else 0))
if len(act):
    e=np.linalg.eigvalsh(Ha.toarray()) if len(act)<3500 else sla.eigsh(Ha,k=4,which='SA',return_eigenvectors=False,tol=1e-6,maxiter=4000); print('smallest eigenvalues',np.sort(e)[:5],'number negative (dense only)',int((e<-1e-9).sum()),'%.0fs'%(time.time()-t0))
