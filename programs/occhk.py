import numpy as np,math,time,sys; from ocfull import *; from show import read
t0=time.time(); ub,v0,y0,u0=model(); z=np.load('runs/ocfull.npz'); L,U,YL,YU=[z[k] for k in ('L','U','YL','YU')]
import cvxpy as cp
# multipliers again, kept this time
v=cp.Variable(N+1); y=cp.Variable(N+1); w=cp.Variable(N); u=cp.Variable(N); e1=(y[1:]-y[:-1])/h-v[:-1]==0; e2=(v[1:]-v[:-1])/h+.2*w+.02*y[:-1]-u==0
p=cp.Problem(cp.Minimize(h/2*cp.sum_squares(y)),[e1,e2,v>=L,v<=U,u>=-UM,u<=UM,y[0]==10,w>=cp.square(v[:-1]),w<=cp.multiply((L+U)[:-1],v[:-1])-(L*U)[:-1]]); p.solve(solver=cp.CLARABEL); l,m=e1.dual_value/h,e2.dual_value/h
s=max((1,-1),key=lambda s:lag(1.,s*l,s*m,0,0,L,U,YL,YU,0.)); lam,mu=s*l,s*m; B=lag(1.,lam,mu,0,0,L,U,YL,YU,0.); np.savez('runs/ocfull_mult.npz',lam=lam,mu=mu); print('bound %.8f'%B,'solver',p.value,'%.0fs'%(time.time()-t0))
print('share of steps with concave speed term (mu<0): %.3f'%np.mean(mu<0),'steps range',np.where(mu<0)[0][[0,-1]] if (mu<0).any() else None,'mean tube width there %.4f'%np.mean((U-L)[:-1][mu<0]),'loss from tube there', float((qmin(np.r_[a*mu,0],np.zeros(N+1),L,U)).sum()))
# 1. separate evaluation from the raw rows
P=read('optcdeg2'); lin=np.zeros(P.n); qd=np.zeros(P.n); y_=np.r_[mu,lam]; const=0.
for k in range(P.m):
    q=y_[k]; assert P.cl[k]==P.cu[k]==0
    for j,c in P.J[k].items(): lin[j]+=q*float(c)
    e=P.con[k]
    if e and e[0]!='n':  # (c*x^2) - x
        t=e[1]; j=t[2][1][1]; qd[j]+=q*float(t[1][1]); assert e[2]==('v',j) and t[2][0]=='^'; lin[j]-=q
for t in P.obj[1:]: qd[t[2][1][1]]+=float(t[1][1])
lo=np.array([float(b_) for b_ in P.lb]); hi=np.array([float(b_) for b_ in P.ub]); iv=np.r_[np.arange(N),150000]; iy=np.arange(N,2*N+1); assert np.all(L>=lo[iv]-1e-9)
lo[iv]=np.maximum(lo[iv],L); hi[iv]=np.minimum(hi[iv],U); lo[iy]=np.maximum(lo[iy],YL); hi[iy]=np.minimum(hi[iy],YU); tot=[]
for j in range(P.n):
    a_,b_=qd[j],lin[j]; c=[a_*t*t+b_*t for t in (lo[j],hi[j])]
    if a_>0 and lo[j]<-b_/(2*a_)<hi[j]: c.append(-b_*b_/(4*a_))
    tot.append(min(c))
print('separate evaluation from raw rows %.8f'%math.fsum(tot),'relative gap %.3e'%((ub-math.fsum(tot))/ub))
# 2. random feasible trajectories: end at speed 0 by choosing the final stretch; must lie in the tube and cost at least the bound
rng=np.random.default_rng(1); ok=0; out=0; low=0; best=9e9; near=[]
def sim(uu):
    V=np.empty(N+1); Y=np.empty(N+1); V[0]=0.; Y[0]=10.; vv=0.; yy=10.
    for i in range(N): yn=yy+h*vv; vv=vv-a*vv*vv-b*yy+h*uu[i]; yy=yn; V[i+1]=vv; Y[i+1]=yy
    return V,Y
for t in range(60):
    if t<30:   # near the best control
        uu=np.clip(u0+rng.choice([.02,.1,.3])*np.repeat(rng.normal(size=50),N//50),-.2,.2)
    else: uu=np.repeat(rng.uniform(-.2,.2,20)*rng.choice([1,2]),N//20).clip(-.2,.2)
    V,Y=sim(uu); hit=None
    for i in range(N-1,0,-50):    # steer back to v=0 from step i with full control
        vv,yy=V[i],Y[i]; tail=[]; 
        for j in range(i,N):
            need=(0-vv+a*vv*vv+b*yy)/h if j==N-1 else np.clip((0-vv+a*vv*vv+b*yy)/h,-.2,.2); tail.append(need); yn=yy+h*vv; vv=vv-a*vv*vv-b*yy+h*need; yy=yn
        if abs(tail[-1])<=.2: hit=i; uu=uu.copy(); uu[i:]=tail; break
        if N-i>6000: break
    if hit is None: continue
    V,Y=sim(uu)
    if V.min()<-1 or abs(V[-1])>1e-9: continue
    J=h/2*np.sum(Y*Y); ok+=1; bad=(V<L-1e-9).any() or (V>U+1e-9).any() or (Y<YL-1e-9).any() or (Y>YU+1e-9).any(); out+=bad; low+=J<B; best=min(best,J)
print('feasible trajectories',ok,'outside tube',out,'below bound',low,'cheapest %.5f'%best,'%.0fs'%(time.time()-t0))
