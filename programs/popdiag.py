# recompute violating boxes in 60-digit arithmetic: is the point value wrong, or the box bound?
import mpmath as mp, numpy as np
from scipy.optimize import nnls
mp.mp.dps=60; N=50; z0=mp.mpf(10)/N; D=np.loadtxt('runs/popdynm50_data.txt')
def curves(k,j):
    # stage i -> j with unit transfer rates: exact collocation propagator, lower bidiagonal matrix
    n=j+1; A=mp.zeros(n)
    for a in range(n):
        A[a,a]=-k[a]*z0
        if a: A[a,a-1]=z0
    I=mp.eye(n); A2=A*A; den=(I-A/2+A2/12)**-1; R=den*(I+A/2+A2/12); H=den*(I-A2/24)
    out=np.zeros((21,n)); P=mp.eye(n); e=0
    for t in range(21):
        q=t*N/20; f=int(q+1e-9)
        while e<f: P=R*P; e+=1
        M=H*P if q-f>.25 else P
        for i in range(n): out[t,i]=float(M[j,i])
    return out
def mis(k,j):
    B=curves(k,j); s=np.linalg.norm(B,axis=0); s[s==0]=1; return 1e-3*nnls(B/s,D[:,j],maxiter=10000)[1]**2
K=lambda u: mp.mpf(u)/(1-mp.mpf(u)) if u<1 else mp.mpf(10)**17
rows=[l.split() for l in open('runs/popbad50.txt') if l.startswith('BAD')]
for r in rows[:32]:
    j=int(r[1]); bd,mn,c=map(float,r[2:5]); v=np.array(list(map(float,r[5:]))).reshape(-1,3)
    pt=mis([K(u) for u in v[:,2]],j); ce=mis([K(.5*(a+b)) for a,b in v[:,:2]],j)
    print('stage',j+1,'bound %.4g | point: C++ %.4g exact %.4g | centre: C++ %.4g exact %.4g |'%(bd,mn,pt,c,ce),'POINT WRONG' if pt>=bd*(1-1e-6) else 'BOUND WRONG','k',' '.join('%.3g'%float(K(u)) for u in v[:,2]),flush=True)
