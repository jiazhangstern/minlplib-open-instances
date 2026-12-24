import sys,numpy as np; sys.path.insert(0,'.'); from numba import njit
@njit(cache=True)
def f(s,l,r,T):    # 4*sum of s_a s_b s_c s_d, a+d=b+c, inside [l,r), d-a>=T
    E=0
    for a in range(l,r):
        for d in range(max(a+3,a+T),r):
            c=0
            for g in range(1,(d-a+1)//2): c+=s[a+g]*s[d-g]
            E+=s[a]*s[d]*c
    return 4*E
@njit(cache=True)
def fmin(n,T,it,seed):
    np.random.seed(seed); best=10**9
    for t in range(it):
        s=np.where(np.random.random(n)<.5,1,-1); v=f(s,0,n,T)
        while True:
            bj=-1; bv=v
            for j in range(n):
                s[j]=-s[j]; w=f(s,0,n,T); s[j]=-s[j]
                if w<bv: bv=w; bj=j
            if bj<0: break
            s[bj]=-s[bj]; v=bv
        best=min(best,v)
    return best
if __name__=='__main__':
    from show import *
    for nm in ('30-30','50-50'):
        n='autocorr_bern'+nm; P=read(n); x=min((solx(P,z) for z in readsol(n).values()),key=lambda x:objective(P,x)); N=len(P.int); s=np.array([1 if x[j]>.5 else -1 for j in P.int],dtype=np.int64); q=[tuple(map(int,l.split())) for l in open(f'autocorr/{n}.txt').read().split('\n')[1:] if l]; const=[t[0] for t in q if t[1]==0][0]; pr=sum(t[0]*int(s[t[2]]*s[t[3]]) for t in q if t[1]==2); m={(t[2],t[5]):t[0]//4 for t in q if t[1]==4}; T=min(d-a for (a,d),v in m.items() if v>1); assert all(v==(min(a,N-1-d)+1 if d-a>=T else 1) for (a,d),v in m.items()),'rule'
        w=[(N,int(f(s,0,N,0)))]+[(N-2*i,int(f(s,i,N-i,T))) for i in range(1,N//2) if N-2*i>T]; own=[int(fmin(N,0,400,1))]+[int(fmin(k,T,400,1)) for k,_ in w[1:]]
        print(nm,'span rule holds everywhere, T',T,'listed',objective(P,x),'rebuilt',const+pr+sum(v for _,v in w),'variable part',sum(v for _,v in w),'sum of own minimums',sum(own)); print('  ',[(k,v,o) for (k,v),o in zip(w,own)])
