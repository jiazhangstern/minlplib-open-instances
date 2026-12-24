import sys,numpy as np; sys.path.insert(0,'..'); sys.path.insert(0,'.')
from numba import njit
@njit(cache=True)
def f(s,l,r):    # 4*(sum of four-spin products a+d=b+c inside [l,r)) = sum_d C_d^2 - n(n-1)/2 - pairterms
    n=r-l; E=0
    for d in range(1,n):
        c=0
        for i in range(l,r-d): c+=s[i]*s[i+d]
        E+=c*c
    a=0;b=0
    for i in range(l,r):
        if (i-l)&1: a+=s[i]
        else: b+=s[i]
    return E-n*(n-1)//2-(a*a+b*b-n)
@njit(cache=True)
def fmin(n,it,seed):
    np.random.seed(seed); best=10**9
    for t in range(it):
        s=np.where(np.random.random(n)<.5,1,-1); v=f(s,0,n); imp=True
        while imp:
            imp=False; bj=-1; bv=v
            for j in range(n):
                s[j]=-s[j]; w=f(s,0,n); s[j]=-s[j]
                if w<bv: bv=w; bj=j
            if bj>=0: s[bj]=-s[bj]; v=bv; imp=True
        if v<best: best=v
    return best
if __name__=='__main__':
    from show import *
    for nm in ('30-30','40-40','45-45','50-50'):
        n='autocorr_bern'+nm; P=read(n); x=min((solx(P,z) for z in readsol(n).values()),key=lambda x:objective(P,x)); N=len(P.int); s=np.array([1 if x[j]>.5 else -1 for j in P.int],dtype=np.int64)
        L=open(f'autocorr/{n}.txt').read().split('\n')[1:]; q=[tuple(map(int,l.split())) for l in L if l]; const=[t[0] for t in q if t[1]==0][0]; pr=sum(t[0]*int(s[t[2]]*s[t[3]]) for t in q if t[1]==2)
        w=[(N-2*i,int(f(s,i,N-i))) for i in range(N//2) if N-2*i>=4]; tot=const+pr+sum(v for _,v in w); m=[(k,int(fmin(k,3000 if k<40 else 1500,1))) for k,_ in w]
        print(nm,'listed',objective(P,x),'rebuilt',tot,'const',const,'pair part',pr,'sum f',sum(v for _,v in w),'sum of separate minimums (heuristic)',sum(v for _,v in m)); print('   per window (size, value at best, own minimum):',[(k,v,b) for (k,v),(_,b) in zip(w,m)])
