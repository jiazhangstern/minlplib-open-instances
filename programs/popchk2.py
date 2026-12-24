# independent check: box bounds of the fixed program against 60-digit values at points of the same boxes
import subprocess,sys,numpy as np
src=open('popdiag.py').read().split("rows=[")[0]; exec(src)
exe='./popbb'; D0='runs/popdynm50_data.txt'
def bound(v,j):
    a=[exe,'50',str(j+1),'6500',D0,'1','1','b']+['%.17g'%x for l in range(j+1) for x in v[l,:2]]
    return float(subprocess.run(a,capture_output=True,text=True).stdout.strip().split()[-1])
from scipy.optimize import lsq_linear
YM=D[0]+np.sqrt(1000*6500.)
def mis(k,j):
    # true model weights: initial population y_i in [0,YM_i], transfer rates at most k_l
    C=curves(k,j); 
    for i in range(j):
        q=1.0
        for l in range(i,j): q*=float(k[l])
        C[:,i]*=q
    s=np.linalg.norm(C,axis=0); s[s==0]=1; a=nnls(C/s,D[:,j],maxiter=10000); 
    if (a[0]/s<=YM[:j+1]).all(): return 1e-3*a[1]**2
    u=np.maximum(YM[:j+1]*s,1e-300); r=min((lsq_linear(C/s,D[:,j],bounds=(0,u),method=m,tol=1e-14,max_iter=2000).cost*2 for m in ('bvls','trf')))
    return 1e-3*r
bad=0; n=0; pos=0; tight=0
rows=[l.split() for l in open('runs/popbad50.txt') if l.startswith('BAD')]
B=[(int(r[1]),np.array(list(map(float,r[5:]))).reshape(-1,3)) for r in rows]
r=np.random.default_rng(int(sys.argv[1]))
for q in range(int(sys.argv[2])):
    j=int(r.integers(1,5)); w=10**r.uniform(-4,-.3); x=r.uniform(-4,12,j+1)
    for l in range(1,j+1):
        if r.random()<.35: x[l]=x[l-1]
    lo=np.exp(x-w); hi=np.exp(x+w); lo=lo/(1+lo); hi=hi/(1+hi); B.append((j,np.c_[lo,hi,lo+r.random(j+1)*(hi-lo)]))
if int(sys.argv[1])>1: B=B[32:]
for j,v in B:
    b=bound(v,j); n+=1
    if b<=0: continue
    pos+=1; m=min(mis([K(u) for u in v[:,2]],j),mis([K(u) for u in v[:,0]],j)); tight=max(tight,b/m)
    if b>m*(1+1e-7): bad+=1; print('VIOLATION',j,b,m)
print('boxes',n,'positive bound',pos,'violations',bad,'closest ratio %.7f'%tight)
