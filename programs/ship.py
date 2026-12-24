"""shiporig: x0,x1,x2 appear only in lower-bound rows and increase the objective, so at given (x3,x4,x9) each takes its smallest value.
Eliminate x5=x3+sqrt(x4^2-x9^2), q=x9/2*(.8x3+x4/3), x_{6+i}=q x_i.  Rows 4-6: x_{6+i} x9/2>=2.2(k_i x5)^{4/3}; rows 7-9: x_{6+i}>=k_i x5; rows 10-15: x_i>=.2+a_i x3, .2+a_i x4; x_i>=1.05.
objective=.0039(x3+x4)/x5*sum c_i max(...)."""
import numpy as np, numba as nb, sys, time; from nl import *; from ledger import rec
P=read('shiporig'); K=np.array([8.4652734375,9.65006510416667,8.8716796875]); C=np.array([495.,385.,315.]); A=np.array([.0111771747883801,.0137655360411427,.0155663872253648])
def F(x3,x4,x9):
    x5=x3+np.sqrt(x4*x4-x9*x9); q=.5*x9*(.8*x3+.333333333333333*x4); v=[max(1.05,.2+a*x3,.2+a*x4,k*x5/q,2.2*(k*x5)**1.33333333333333/(.5*x9*q)) for a,k in zip(A,K)]; return .0039*(x3+x4)*(C@np.array(v))/x5,v,x5,q
sol=solx(P,next(iter(readsol('shiporig').values()))); print('model',objective(P,sol),'reduced',F(sol[3],sol[4],sol[9])[0]); from scipy.optimize import minimize
if __name__!='__main__': rng=None
f=lambda u:F(*u)[0] if u[1]>=u[2]>=1 and u[0]>-1e3 and u[0]+math.sqrt(u[1]**2-u[2]**2)>0 and .8*u[0]+u[1]/3>0 else 1e9
if __name__=='__main__':
    rng=np.random.default_rng(0); best=min((minimize(f,[s[3],s[4],s[9]] if i==0 else [rng.uniform(1,200),*sorted(rng.uniform(1,200,2))[::-1]],method='Nelder-Mead',options=dict(xatol=1e-11,fatol=1e-13,maxiter=3000)) for s in [sol] for i in range(40)),key=lambda r:r.fun); print('best local',best.fun,best.x,F(*best.x)[1:3])
    print('bounds',P.lb,P.ub)
