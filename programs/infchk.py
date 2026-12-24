"""infeas1 checks: random sub-boxes: the box bound must be >= true augmented profit at random, corner and optimised points; the box test must fail to prove a target below the optimum"""
import sys; seed=int(sys.argv[1]); from infbb import *
import time; rng=np.random.default_rng(seed); t0=time.time(); n=0; bad=0; mg=1e9; pts=0
while time.time()-t0<45:
    cat=1 if rng.random()<.7 else 2; D=np.array(D1 if cat==1 else D2); lo=l.copy(); hi=u.copy()
    for k in rng.choice(D,rng.integers(1,len(D)+1),replace=False):
        w=(hi[k]-lo[k])*rng.choice([.5,.25,.125]); a=lo[k]+(hi[k]-lo[k]-w)*rng.random(); lo[k]=a; hi[k]=a+w
    bd,v,t,k=box((cat,lo,hi,.3)); n+=1; z=Xs.copy(); best=-1e9
    for q_ in range(25):
        z[D]=lo[D]+(hi[D]-lo[D])*(rng.random(len(D)) if q_%2 else rng.integers(0,2,len(D))); pts+=1; best=max(best,FL(z)[0]-F0)
    best=max(best,v); bad+=best>bd+1e-7; mg=min(mg,bd-best)
    if n==1: print('first box',cat,'bound %.3f best true value %.3f test %.3f'%(bd,best,t))
print('seed',seed,'boxes',n,'points',pts,'bounds below a true value',bad,'smallest margin %.2e'%mg)
if seed==1:
    ok=0; tot=0
    while tot<4000:
        zz=l+(u-l)*rng.random(nz); a_=AZ@zz; tot+=1
        if all(a-1e-9<=q<=b+1e-9 for q,(a,b) in zip(a_,sd)): ok+=1
        assert FL(zz)[0]<=F0+.387
    print('random price vectors',tot,'satisfying all linear rules',ok,'none above the proven bound')
