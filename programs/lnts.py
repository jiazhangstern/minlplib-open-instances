"""lnts: rigorous lower bound on h via a 3-multiplier dual, verified in ball arithmetic (Arb).
Unknown angles u_i, controls (c_i,s_i)=(cos u_i, sin u_i) in the unit disc (relaxation). For fixed h>0 the end conditions read
  vx: 100h * sum w_i c_i = 45 ;  vy: 100h * sum w_i s_i = 0 ;  y: 100h^2 * sum d_i s_i = 5
Dual: for a,b,g with a,g>=0 : a*45/(100h) + g*5/(100h^2) <= sum_i |(a w_i, b w_i + g d_i)|.
LHS decreases in h, RHS is independent of h => every h <= h0 is infeasible if LHS(h0) > RHS."""
from nl import *
from scipy.optimize import minimize
from flint import arb, ctx
ctx.prec=200
def data(n):
    N=n+1; w=np.ones(N); w[0]=w[-1]=.5
    # vy_k = 100h * sum_{i} W[k,i] s_i (trapezoid); y_N = h * sum_k w_k vy_k
    W=np.zeros((N,N))
    for k in range(1,N): W[k]=W[k-1]; W[k,k-1]+=.5; W[k,k]+=.5
    return w, w@W
def solve(name):
    P=read(name); n=int(re.sub(r'\D','',name)); N=n+1; w,d=data(n)
    # --- check the model really is this one: evaluate every constraint at a random control sequence built by my recursion
    rng=np.random.default_rng(1); u=rng.uniform(-1.5,1.5,N); h=.01; x=np.zeros(P.n)
    c,s=100*np.cos(u),100*np.sin(u); vx=np.zeros(N); vy=np.zeros(N); X=np.zeros(N); Y=np.zeros(N)
    for i in range(n):
        vx[i+1]=vx[i]+.5*h*(c[i]+c[i+1]); vy[i+1]=vy[i]+.5*h*(s[i]+s[i+1]); X[i+1]=X[i]+.5*h*(vx[i]+vx[i+1]); Y[i+1]=Y[i]+.5*h*(vy[i]+vy[i+1])
    H=3*N; x[:N]=u; x[N:2*N]=vx; x[2*N:3*N]=vy; x[H]=h; x[H+1:H+1+N]=X; x[H+1+N:H+1+2*N]=Y
    res=max(abs(activity(P,k,x)-P.cl[k]) for k in range(P.m)); eq=all(P.cl[k]==P.cu[k] for k in range(P.m))
    assert P.n==5*N+1 and res<1e-12 and eq, res
    fx={j:P.lb[j] for j in range(P.n) if P.lb[j]==P.ub[j]}
    exp={N:0,2*N:0,H+1:0,H+1+N:0,2*N-1:45,3*N-1:0,H+2*N:5}; assert fx==exp,fx
    assert P.g=={**{H:float(n)}} or {k:v for k,v in P.g.items() if v}=={H:float(n)},P.g
    assert abs(vy[-1]-h*w@s)<1e-12 and abs(Y[-1]-h*h*(d@s))<1e-12
    # smallest h: scale a=1; maximize h0(b,g)= root of 45/(100h)+5g/(100h^2)=R(b,g)
    def h0(z):
        b,g=z; g=abs(g); R=np.hypot(w,b*w+g*d).sum(); return -(.45+np.sqrt(.45**2+4*R*.05*g))/(2*R)
    best=None
    for g0 in (.001,.01,.1): 
        for b0 in (0,-.5,-2):
            r=minimize(h0,[b0,g0],method='Nelder-Mead',options=dict(xatol=1e-13,fatol=1e-17,maxiter=4000,maxfev=8000))
            if best is None or r.fun<best.fun: best=r
    b,g=best.x; g=abs(g); h=-best.fun*(1-1e-12)
    A=lambda v: arb(float(v))        # exact dyadic multipliers and weights
    R=sum(((A(wi))**2+(A(b)*A(wi)+A(g)*A(di))**2).sqrt() for wi,di in zip(w,d))
    L=arb(45)/(100*A(h))+A(g)*5/(100*A(h)**2)
    return n*h, bool(L>R), objective
D=table().set_index('name')
for nm in ['lnts50','lnts100','lnts200','lnts400']:
    lb,ok,_=solve(nm); pb=D.primalbound[nm]; print(nm,'listed dual',D.dualbound[nm],'NEW dual %.12f'%lb,'verified',ok,'listed primal',pb,'relgap %.2e'%((pb-lb)/lb))
