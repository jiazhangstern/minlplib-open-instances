"""pricing050: min c.x s.t. sum_j f_ij(x_j)>=r_i, 0<=x<=10, f=a x exp(-k x^p), p in {1,2,3}: f''<0 on [0,10] (checked for each term), so the problem is convex; bound = Lagrangian dual, each 1-d minimum taken by a verified tangent bound"""
from nl import *; from ledger import rec; from ipo import Loc; import numpy as np, re, mpmath as mp
P=read('pricing050'); n=P.n; T=[]; assert P.sense=='max' and not P.int
def leaf(e):                                   # neg(exp((-k*(x^p)))*(a*x)) -> i,a,k,p
    assert e[0]=='neg' and e[1][0]=='*'; ex,lin=e[1][1:]; assert ex[0]=='exp' and (lin[0]=='v' or (lin[0]=='*' and lin[1][0]=='n' and lin[2][0]=='v')),e; a,j=(1.,lin[1]) if lin[0]=='v' else (float(lin[1][1]),lin[2][1]); q=ex[1]
    if q[0]=='neg': k=-1. if q[1][0]!='*' else -float(q[1][1][1]); b=q[1] if q[1][0]!='*' else q[1][2]
    else: assert q[0]=='*' and q[1][0]=='n'; k=float(q[1][1]); b=q[2]
    p=1 if b==('v',j) else int(float(b[2][1])); assert b==('v',j) or (b[0]=='^' and b[1]==('v',j)); return j,a,-k,p
A=np.zeros((P.m,n));K=np.zeros((P.m,n));E=np.ones((P.m,n)); rhs=np.zeros(P.m)
for i in range(P.m):
    assert P.cl[i]==-np.inf and not any(P.J[i].values()); rhs[i]=-P.cu[i]
    for t in P.con[i][1:]: j,a,k,p=leaf(t); assert A[i,j]==0 and a>0 and k>0; A[i,j],K[i,j],E[i,j]=a,k,p
# f=a x e^{-u}, u=k x^p: f''=a k p x^{p-1} e^{-u}(p u-(p+1)) <0  <=>  p*k*10^p < p+1
assert (E*K*10.**E<E+1)[A>0].all(); c=-np.array([P.g.get(j,0) if isinstance(P.g,dict) else P.g[j] for j in range(n)],float); assert (np.array(P.lb)==0).all() and (np.array(P.ub)==10).all()
f=lambda x:A*x*np.exp(-K*x**E); df=lambda x:A*np.exp(-K*x**E)*(1-E*K*x**E); xs=[solx(P,q) for q in readsol('pricing050').values()]; x0=max(xs,key=lambda x:objective(P,x)); print('listed',objective(P,x0),violation(P,x0))
def inner(y):                                  # argmin_x c x - sum_i y_i f_i(x): convex, bisection on the derivative
    l=np.zeros(n);h=np.full(n,10.); 
    for _ in range(70): m=(l+h)/2; g=c-y@df(m); l=np.where(g<0,m,l);h=np.where(g<0,h,m)
    return (l+h)/2
def dual(y): x=inner(y); g=c-y@df(x); v=c*x-y@f(x)-np.where((x>1e-12)&(x<10-1e-12),abs(g)*10,np.where(x<=1e-12,np.maximum(-g,0)*10,np.maximum(g,0)*10)); return y@rhs+v.sum(),x,rhs-f(x).sum(1)
from scipy.optimize import minimize
r=minimize(lambda y:(-dual(y)[0],-dual(y)[2]),np.ones(P.m),jac=True,bounds=[(0,None)]*P.m,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-16,gtol=1e-11)); y=r.x; v,x,g=dual(y); print('dual',v,'y',y,'residual',g); L=Loc(P,tol=1e-10,it=500,cpu=20); q=L(np.array(x)); print('ipopt',q[1],q[2]); xb=q[0] if q[2]<1e-9 and q[1]>objective(P,x0) else x0
R=rec('pricing050',-(v-1e-9*abs(v)),'rigorous','hidden convexity (each demand term a x exp(-k x^p) is concave on [0,10]); Lagrangian dual bound',x=list(xb)); print({k:R[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
