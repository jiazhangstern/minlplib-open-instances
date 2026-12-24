import numpy as np,time; from ocfull import *
t0=time.time(); ub,v0,y0,u0=model(); z=np.load('runs/ocfull.npz'); L,U,YL,YU=[z[k] for k in ('L','U','YL','YU')]; q=np.load('runs/ocfull_mult.npz'); B=lag(1.,q['lam'],q['mu'],0,0,L,U,YL,YU,0.)
rng=np.random.default_rng(5); M=600; kind=np.arange(M)%4; seg=np.where(kind<2,rng.choice([10,40,100],M),rng.choice([4,10,20],M)); G=[rng.normal(size=k) for k in seg]; amp=rng.choice([0.,.01,.03,.1,.3],M); end=rng.uniform(.5,8,M)/20*N
v=np.zeros(M); y=np.full(M,10.); J=h/2*y*y; mrg=np.full(M,9.); vmin=np.zeros(M); K=np.array([[G[t][min(int(i*seg[t]/200),seg[t]-1)] for t in range(M)] for i in range(200)])
for i in range(N):
    g=K[i*200//N]; uu=np.where(kind<2,u0[i]+amp*g,np.where(kind==2,.2*np.sign(g),.15*g)); hold=(0-v+a*v*v+b*y)/h; uu=np.clip(np.where(i>=N-end,hold,uu),-UM,UM); yn=y+h*v; v=v-a*v*v-b*y+h*uu; y=yn; J+=h/2*y*y; vmin=np.minimum(vmin,v)
    if i==N-1: break
    mrg=np.minimum(mrg,np.minimum(np.minimum(v-L[i+1],U[i+1]-v),np.minimum(y-YL[i+1],YU[i+1]-y)))
f=(abs(v)<1e-9)&(vmin>=-1); print('trajectories',M,'feasible',f.sum(),'by kind',np.bincount(kind[f],minlength=4),'outside tube',int((mrg[f]<-1e-9).sum()),'smallest margin %.2e'%mrg[f].min(),'below bound',int((J[f]<B).sum()),'bound %.6f cheapest'%B,np.round(np.sort(J[f])[:6],5),'%.0fs'%(time.time()-t0))
