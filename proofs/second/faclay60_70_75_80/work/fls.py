"""iterated local search for single-row layout: python fls.py n SECONDS SEED   (reads runs/faclayN.dat)"""
import sys,time,numpy as np,numba as nb,os
def rd(n):
    L=open('runs/faclay%d.dat'%n).read().split('\n'); k=int(L[0]); l=np.array(L[1].split(),float); c=np.array([r.split() for r in L[2:2+k]],float); assert (c==c.T).all(); return k,l,c
@nb.njit(cache=True)
def between(p,l,c):          # sum c_ij * total length strictly between
    n=len(p); pos=np.zeros(n); s=0.
    for i in range(n): pos[i]=s; s+=l[p[i]]
    v=0.
    for i in range(n):
        for j in range(i+1,n): v+=c[p[i],p[j]]*(pos[j]-pos[i]-l[p[i]])
    return v
@nb.njit(cache=True)
def pref(p,c,S):             # S[a,k]=sum of c[a,p[t]] for t<k
    n=len(p)
    for a in range(n):
        s=0.
        for k in range(n): S[a,k]=s; s+=c[a,p[k]]
        S[a,n]=s
@nb.njit(cache=True)
def descend(p,l,c,S):
    n=len(p); tot=0.
    while True:
        pref(p,c,S); best=-1e-9; bi=bj=-1; typ=0
        for i in range(n):
            a=p[i]; T=S[a,n]; d=0.
            # move a to the right past p[i+1..j]
            for j in range(i+1,n):
                b=p[j]; La=S[a,j]; Ra=T-S[a,j+1]; Lb=S[b,j]-c[a,b]; Rb=S[b,n]-S[b,j+1]
                d+=l[b]*(La-Ra)-l[a]*(Lb-Rb)
                if d<best: best=d; bi=i; bj=j; typ=1
            d=0.
            for j in range(i-1,-1,-1):
                b=p[j]; Lb=S[b,j]; Rb=S[b,n]-S[b,j+1]-c[a,b]; La=S[a,j]; Ra=T-S[a,j+1]
                d+=l[a]*(Lb-Rb)-l[b]*(La-Ra)
                if d<best: best=d; bi=i; bj=j; typ=1
        if typ==0:
            v0=between(p,l,c)      # swap neighbourhood, full evaluation via moves
            fnd=False
            for i in range(n):
                for j in range(i+2,n):
                    p[i],p[j]=p[j],p[i]; v=between(p,l,c)
                    if v<v0-1e-9: v0=v; fnd=True
                    else: p[i],p[j]=p[j],p[i]
                if fnd: break
            if not fnd: return
            continue
        a=p[bi]
        if bj>bi:
            for t in range(bi,bj): p[t]=p[t+1]
        else:
            for t in range(bi,bj,-1): p[t]=p[t-1]
        p[bj]=a
@nb.njit(cache=True)
def run(l,c,seed,its,p0,best,pbest,cur0):
    np.random.seed(seed); n=len(l); S=np.zeros((n,n+1)); cur=p0.copy(); vc=cur0
    for it in range(its):
        q=cur.copy(); r=np.random.random()
        if r<.5:
            for _ in range(np.random.randint(2,7)): i=np.random.randint(n); j=np.random.randint(n); q[i],q[j]=q[j],q[i]
        elif r<.8:
            i=np.random.randint(n-2); j=min(n,i+np.random.randint(3,16)); q[i:j]=q[i:j][::-1].copy()
        else:
            i=np.random.randint(n-4); w=np.random.randint(2,10); s=q[i:i+w].copy(); rest=np.concatenate((q[:i],q[i+w:])); k=np.random.randint(len(rest)+1); q=np.concatenate((rest[:k],s,rest[k:]))
        descend(q,l,c,S); v=between(q,l,c)
        if v<vc-1e-9 or np.random.random()<np.exp(-(v-vc)/(2e-4*vc)): cur=q; vc=v
        if v<best-1e-9: best=v; pbest[:]=q
    return best,cur,vc
if __name__=='__main__':
    n,tl,seed=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); k,l,c=rd(n); rng=np.random.default_rng(seed); S=np.zeros((k,k+1)); t0=time.time(); G=1e18; Gp=None; half=sum(c[i,j]*(l[i]+l[j])/2 for i in range(k) for j in range(i+1,k)); print('n',n,'half-length constant',half,flush=True); hist=[]
    while time.time()-t0<tl:
        p=rng.permutation(k); descend(p,l,c,S); v=between(p,l,c); pb=p.copy(); b=v; tt=time.time(); stall=0
        while stall<6 and time.time()-t0<tl:
            b2,p,v=run(l,c,int(rng.integers(1<<30)),60,p,b,pb,v); stall=0 if b2<b-1e-9 else stall+1; b=min(b,b2)
        hist.append(b)
        if b<G-1e-9: G=b; Gp=pb.copy(); print('  between-cost',G,'centre-cost',G+half,'%.0fs'%(time.time()-t0),flush=True); np.save('work/fac_%d_%d.npy'%(n,seed),Gp)
    print('FINAL n',n,'seed',seed,'between',G,'centre',G+half,'runs',len(hist),'hits of best',sum(h<G+1e-6 for h in hist),flush=True)
