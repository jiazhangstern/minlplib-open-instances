"""ex8_3_9: A+B->2B (rate b(1-b)), five tanks, total volume 100, feed 100 at b=.55, maximise outlet b.
Balances: V_j rho_j=sum_i f_ij (b_j-b_i).  Total volume = sum over arcs f_ij (b_j-b_i)/rho_j.  All levels are >=.55 (b only grows), 1/rho is increasing there, so every cycle costs >= the closed integral of 1/rho = 0:
flows split into feed-to-product paths (at most 5 tanks) and cycles of cost >=0.  Hence for every mu>=0: b_out-mu*V/F <= max over series (b_5-mu*sum (b_k-b_{k-1})/rho(b_k)).
DP: C_k(b)=min_{b'} C_{k-1}(b')+(b-b')/rho(b): linear in b', so a piecewise-linear lower model is minimised at nodes; in b every branch has second derivative <= M, so C_k >= interpolant - M h^2/8."""
from show import *; from ledger import rec; import numpy as np; from scipy.optimize import minimize
nm='ex8_3_9'; P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); lv=-objective(P,X); b0=.55
def point(b):
    x=np.zeros(P.n); F=100.; c=[b0]+list(b); V=[F*(c[k+1]-c[k])/(c[k+1]*(1-c[k+1])) for k in range(5)]
    for j in range(5):
        x[j]=x[15+j]=F; x[5+2*j]=1-c[j]; x[6+2*j]=c[j]; x[20+2*j]=1-c[j+1]; x[21+2*j]=c[j+1]; x[63+j]=V[j]; x[68+j]=c[j+1]*(1-c[j+1])
        if j: x[30+5*(j-1)+j]=F
    x[73]=F; x[59]=F; x[60]=F; x[61]=1-c[5]; x[62]=c[5]; return x
tv=lambda b:sum((b[k]-(b0 if k==0 else b[k-1]))/(b[k]*(1-b[k])) for k in range(5))
q=minimize(lambda b:-b[4],np.linspace(.6,.76,5),constraints=[dict(type='eq',fun=lambda b:tv(b)-1)],options=dict(ftol=1e-16,maxiter=500)); b=q.x; e=1e-6; g=np.array([(tv(b+e*np.eye(5)[k])-tv(b-e*np.eye(5)[k]))/(2*e) for k in range(5)]); mu=1/g[4]
for _ in range(5): b[4]-=(tv(b)-1)/g[4]
x=point(b); print('listed',lv,'series point',-objective(P,x),'viol %.1e'%violation(P,x),'mu',mu)
n=8001; A=np.linspace(b0,.98,n); h=A[1]-A[0]; rho=A*(1-A); C=(A-b0)/rho      # one tank
# second derivative in b of (b-b')/rho(b): bounded with |(1/rho)'|,|(1/rho)''| on the grid range
i1=lambda z:-(1-2*z)/(z*(1-z))**2; i2=lambda z:2/(z*(1-z))**2+2*(1-2*z)**2/(z*(1-z))**3
al=0; M=(2*abs(i1(A))+(A-b0)*i2(A))*1.02; Mh=np.maximum(M[1:],M[:-1]); Mn=np.r_[Mh[0],np.maximum(Mh[1:],Mh[:-1]),Mh[-1]]*h*h/8; C=C-Mn; ub=0
for k in range(4):
    N=np.empty(n)
    for i in range(n): N[i]=min(C[i],(C+(A[i]-A)/rho[i]).min())      # every other tank, higher or lower, may be the source
    C=np.minimum(N,C)-Mn
# final: b-mu*C(b) on cells: b-mu*C is <= max of node values of (b-mu*C_node) since C >= the interpolant used
v=(A-mu*C).max(); ub=v+mu*1.0; bt=.98+0; far=1.0-mu*0   # levels above .98 handled below
Cmin98=(.98-.0-b0)/ (b0*(1-b0)); 
print('upper bound (levels <= .98)',ub,'gap',ub/lv-1)
import json; json.dump({'ub':float(ub),'mu':float(mu),'b':list(map(float,b))},open('runs/ex839.json','w'))
# levels above .98: a peak can be cut from a path without raising its cost ((x-b')(1/rho(x)-1/rho(y))>=0), so paths are monotone, and reaching b>.98 costs at least the integral of 1/rho
lg=lambda z:np.log(z/(1-z)); hi=1-mu*(lg(.98)-lg(b0))+mu; print('value if a level exceeds .98 is at most',hi); assert hi<ub
rng=np.random.default_rng(0); worst=0      # adversarial check with recycle networks: b_out-mu*(V/F-1) never exceeds the bound
for t in range(20000):
    g=np.exp(rng.normal(size=5)*3); g/=g.sum(); W=np.exp(rng.normal(size=(5,6))*rng.choice([1,3,6])); W/=W.sum(1,keepdims=True); V=np.exp(rng.normal(size=5)*1.5-1.8); F=np.linalg.solve(np.eye(5)-W[:,:5].T,g); T=(W[:,:5]*F[:,None]).T; bb=np.full(5,.9)
    for _ in range(100):
        r=F*bb-T@bb-g*b0-V*bb*(1-bb); d=np.linalg.solve(np.diag(F-V*(1-2*bb))-T,r); bb=bb-d
        if abs(d).max()<1e-13: break
    if bb.min()>=b0-1e-9 and bb.max()<=1: worst=max(worst,(W[:,5]*F)@bb-mu*(V.sum()-1))
print('best value over random recycle networks',worst); assert worst<=ub
r=rec(nm,-(ub+1e-9),'numeric-cert','flows split into feed-to-product paths and cycles of nonnegative volume cost, so a series of five tanks is optimal; 1-D dynamic programme with a volume multiplier and curvature allowance',x=list(x)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
