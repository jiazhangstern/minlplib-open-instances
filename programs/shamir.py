"""waternd_shamir: exhaustive proof. 14 diameters for 8 pipes; for fixed diameters the flows are the unique minimiser of a strictly convex energy.
Every combination cheaper than 419 (thousand) is simulated; none may satisfy the head and velocity limits. Reports the smallest head violation found among them."""
import numpy as np, numba as nb, time
C=np.array([2,5,8,11,16,23,32,50,60,90,130,170,300,550]); A=np.array([.000506707479097498,.00202682991638999,.00456036731187748,.00810731966555996,.0182414692475099,.0324292786622399,.0506707479097498,.0729658769900397,.0993146659031096,.129717114648959,.164173223227589,.202682991638999,.245246419883189,.291863507960159])
R=1/(0.76849192909955*(1.27323954473516*A)**2.435); LO=np.array([210,180,190,185,180,195,190.])
@nb.njit(cache=True)
def sim(r,q0):
    # unknowns a=x10 (2->4), b=x13 (4->6); returns head drops and flows
    a,b=q0; f=np.empty(8);h=np.empty(8)
    def flows(a,b,f): f[0]=.31109; f[1]=.28332-a; f[2]=a; f[3]=f[1]-.02777; f[4]=a-.03333-b; f[5]=b; f[7]=b-.09167; f[6]=.05555-f[7]
    for it in range(200):
        flows(a,b,f)
        for i in range(8): h[i]=r[i]*abs(f[i])**1.852*(1. if f[i]>0 else -1.)
        g1=-h[1]-h[3]+h[2]+h[4]; g2=-h[4]+h[5]+h[7]-h[6]
        if abs(g1)+abs(g2)<1e-9*(1+abs(h[1])+abs(h[2])+abs(h[5])+abs(h[6])): return f,h,abs(g1)+abs(g2)
        d=np.empty(8)
        for i in range(8): d[i]=1.852*r[i]*max(abs(f[i]),1e-9)**.852
        H11=d[1]+d[3]+d[2]+d[4]; H22=d[4]+d[5]+d[7]+d[6]; H12=-d[4]; D=H11*H22-H12*H12; da=-(H22*g1-H12*g2)/D; db=-(H11*g2-H12*g1)/D
        E0=0.
        for i in range(8): E0+=r[i]*abs(f[i])**2.852/2.852
        t=1.; sl=g1*da+g2*db
        while t>1e-12:
            flows(a+t*da,b+t*db,f); E=0.
            for i in range(8): E+=r[i]*abs(f[i])**2.852/2.852
            if E<=E0+1e-4*t*sl: break
            t/=2
        a+=t*da;b+=t*db
    return f,h,abs(g1)+abs(g2)
@nb.njit(cache=True)
def viol(ix,R,A,LO,q0):
    r=R[ix]; f,h,res=sim(r,q0); H=np.empty(7); H[0]=210;H[1]=210-h[0];H[2]=H[1]-h[1];H[3]=H[1]-h[2];H[4]=H[3]-h[4];H[5]=H[3]-h[5];H[6]=H[4]-h[6]; v=0.
    # certified margin: with loop mismatch res, every true head differs from the computed one by at most res (secant network, maximum principle);
    # velocity excess is only used when the flows are converged (res<1e-8)
    for i in range(7): v=max(v,LO[i]-H[i]-1.001*res-1e-9)
    if res<1e-8:
        for i in range(8): v=max(v,100*(abs(f[i])-2*A[ix[i]])-1e-4)
    return v,res,f[2],f[5]
@nb.njit(parallel=True,cache=True)
def run(C,R,A,LO,first,cap):
    # split over the first three pipes
    P=[]
    for i in range(14):
        for j in range(14):
            for k in range(14):
                if C[first[0]]+C[i]+C[j]+C[k]+8<=cap: P.append((i,j,k))
    n=len(P); cnt=np.zeros(n,np.int64); mv=np.full(n,1e9); mr=np.zeros(n); arg=np.zeros((n,8),np.int64)
    for q in nb.prange(n):
        ix=np.zeros(8,np.int64); ix[0]=first[0];ix[1],ix[2],ix[3]=P[q]; s=C[ix[:4]].sum(); st=(.15,.09)
        for a in range(14):
            if s+C[a]+6>cap: break
            for b in range(14):
                if s+C[a]+C[b]+4>cap: break
                for c in range(14):
                    if s+C[a]+C[b]+C[c]+2>cap: break
                    for d in range(14):
                        if s+C[a]+C[b]+C[c]+C[d]>cap: break
                        ix[4]=a;ix[5]=b;ix[6]=c;ix[7]=d; v,res,u,w=viol(ix,R,A,LO,st); cnt[q]+=1; st=(u,w)
                        if v<mv[q]: mv[q]=v;arg[q]=ix
                        if res>mr[q]: mr[q]=res
    return cnt,mv,mr,arg
if __name__=='__main__':
    nb.set_num_threads(5); d={}
    for l in open('data/minlplib/x_sol/minlplib/sol/waternd_shamir.p1.sol'):
        s=l.split(); d[s[0]]=float(s[1])
    ix=np.array([max(range(14),key=lambda t:d.get('b%d'%(24+14*p+t),0)) for p in range(8)]); print('listed design',ix,'cost',C[ix].sum(),'violation/residual',viol(ix,R,A,LO,(.15,.09))[:2],'flows',d['x10'],d['x13'],viol(ix,R,A,LO,(.15,.09))[2:])
    w=np.zeros(420,np.int64); w[0]=1
    for _ in range(7): z=np.zeros_like(w); [z.__setitem__(slice(c,None),z[c:]+w[:-c]) for c in C if c<420]; w=z
    for f in (9,10,11,12): print('first pipe',C[f],'velocity ok',.31109<=2*A[f],'combinations',w[:max(0,418-C[f]+1)].sum())
    t=time.time(); run(C,R,A,LO,np.array([12]),318+22); tot=0; best=(1e9,)
    for f in (12,11,10):
        cn,mv,mr,arg=run(C,R,A,LO,np.array([f]),418); i=mv.argmin(); tot+=cn.sum(); best=min(best,(mv[i],tuple(arg[i]),C[arg[i]].sum())); print('first',C[f],'simulated',cn.sum(),'min violation',mv[i],arg[i],'cost',C[arg[i]].sum(),'max residual',mr.max(),'%.0fs'%(time.time()-t),flush=True)
    if best[0]>1e-4: from ledger import rec; print(rec('waternd_shamir',419000.,'exact','all %d diameter choices costing at most 418000 simulated; every one violates a head or velocity limit by a margin exceeding its own convergence error (smallest certified margin %.3g)'%(tot,best[0]),optimal=True))
