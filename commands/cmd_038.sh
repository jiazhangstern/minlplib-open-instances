# recorded: eg_disc_s, eg_int_s
cd . && cat > eg_bb.py <<'EOF'
"""eg_int_s / eg_disc_s / eg_disc2_s: box branch and bound. Row k:  t >= l_k - r_k(x)  (or l<=r_k<=u), r_k = c0+lin.x+sum_j C_j prod_i exp(-A_ji (x_i-Q_ji)^2).
Node bound: max over rows of a guaranteed lower bound of l_k-r_k on the box (natural interval bound and mean-value form with interval gradient, the better one),
strengthened by convex combinations of rows (centre linearisations, interval Hessian-free: gradient radius goes into the error). Pruned when bound >= UB-eps."""
import sys,time; from egx import *; import numba as nb
@nb.njit(cache=True,fastmath=False)
def node(lo,hi,B,c0,C,A,Q,L,U,lin,ub,D,al,be,er):
    m,T=C.shape; c=(lo+hi)/2; r=(hi-lo)/2; best=-1e300; na=0; gl=np.empty(D);gh=np.empty(D);gc=np.empty(D)
    for k in range(m):
        v=c0[k];vl=c0[k];vh=c0[k]
        for i in range(D):
            gl[i]=lin[k,i];gh[i]=lin[k,i];gc[i]=lin[k,i]; v+=lin[k,i]*c[i]; a=abs(lin[k,i])*r[i]; vl+=lin[k,i]*c[i]-a; vh+=lin[k,i]*c[i]+a
        for j in range(T):
            ec=0.;emin=0.;emax=0.
            for i in range(D):
                a=A[k,j,i]
                if a==0: continue
                z=abs(c[i]-Q[k,j,i]); ec+=a*z*z; w=z-r[i]; 
                if w>0: emin+=a*w*w
                w=z+r[i]; emax+=a*w*w
            co=C[k,j]; e=co*np.exp(-ec); x=np.exp(-emin); y=np.exp(-emax); v+=e
            if co>0: vl+=co*y; vh+=co*x
            else: vl+=co*x; vh+=co*y
            for i in range(D):
                a=A[k,j,i]
                if a==0: continue
                s=-2*a*co; p=s*(lo[i]-Q[k,j,i]); q=s*(hi[i]-Q[k,j,i])
                if p>q: p,q=q,p
                gl[i]+=p*(y if p>0 else x); gh[i]+=q*(x if q>0 else y); gc[i]+=e*(-2*a)*(c[i]-Q[k,j,i])
        dv=0.; ee=0.
        for i in range(D): dv+=max(abs(gl[i]),abs(gh[i]))*r[i]; ee+=max(gh[i]-gc[i],gc[i]-gl[i])*r[i]
        vh=min(vh,v+dv); vl=max(vl,v-dv)
        if B[k]==0:
            if vh<L[k]-1e-9 or vl>U[k]+1e-9: return 1e300,0
        else:
            f=L[k]-vh
            if f>best: best=f
            al[na]=L[k]-v; er[na]=ee
            for i in range(D): be[na,i]=-gc[i]
            na+=1
    if best<ub:                                        # combination of rows: any weights w>=0, sum 1:  sum w(al-er) - sum_i r_i |sum w be_i| is valid
        w=np.zeros(na); g=np.zeros(D); k=0; b0=-1e300
        for q in range(na):
            if al[q]-er[q]>b0: b0=al[q]-er[q];k=q
        w[k]=1.; s0=b0; g[:]=be[k]
        for it in range(40):                              # Frank-Wolfe with exact line search over the best responding row
            d=np.empty(D)
            for i in range(D): d[i]=-r[i]*(1. if g[i]>0 else -1.) if abs(g[i])>1e-12 else 0.
            bv=-1e300;kb=0
            for q in range(na):
                z=al[q]-er[q]
                for i in range(D): z+=be[q,i]*d[i]
                if z>bv: bv=z;kb=q
            cur=s0
            for i in range(D): cur-=r[i]*abs(g[i])
            if cur>best: best=cur
            if bv<=cur+1e-7 or best>=ub: break
            tb=0.;vb=cur; sk=al[kb]-er[kb]
            for i in range(D):                             # breakpoints of the concave piecewise linear line function
                h=be[kb,i]-g[i]
                if h!=0:
                    t=-g[i]/h
                    if 0<t<1:
                        z=(1-t)*s0+t*sk
                        for l in range(D): z-=r[l]*abs((1-t)*g[l]+t*be[kb,l])
                        if z>vb: vb=z;tb=t
            if tb==0.: tb=1./(it+3)
            s0=(1-tb)*s0+tb*sk
            for i in range(D): g[i]=(1-tb)*g[i]+tb*be[kb,i]
    return best,na
@nb.njit(cache=True)
def solve(lo0,hi0,isint,sc,B,c0,C,A,Q,L,U,lin,ub,maxn):
    D=lo0.size; m=B.size; al=np.empty(m);be=np.empty((m,D));er=np.empty(m); SL=np.empty((4000,D));SH=np.empty((4000,D)); SL[0]=lo0;SH[0]=hi0; n=1; cnt=0
    while n:
        n-=1; lo=SL[n].copy();hi=SH[n].copy(); cnt+=1
        if cnt>maxn: return cnt,lo
        b,_=node(lo,hi,B,c0,C,A,Q,L,U,lin,ub,D,al,be,er)
        if b>=ub: continue
        bi=0;bw=-1.
        for i in range(D):
            w=(hi[i]-lo[i])*sc[i]
            if w>bw: bw=w;bi=i
        if bw<1e-7: return -cnt,lo
        SL[n]=lo;SH[n]=hi;SL[n+1]=lo;SH[n+1]=hi
        if isint[bi]: z=np.floor((lo[bi]+hi[bi])/2); SH[n,bi]=z; SL[n+1,bi]=z+1
        else: z=(lo[bi]+hi[bi])/2; SH[n,bi]=z; SL[n+1,bi]=z
        n+=2
    return cnt,lo0
@nb.njit(parallel=True,cache=True)
def par(LO,HI,isint,sc,B,c0,C,A,Q,L,U,lin,ub,maxn,cn,wh):
    for i in nb.prange(len(LO)): cn[i],wh[i]=solve(LO[i],HI[i],isint,sc,B,c0,C,A,Q,L,U,lin,ub,maxn)
def setup(nm):
    P,X,t,K,I=extract(nm); m=len(K);D=len(X); f=lambda i:np.array([k[i] for k in K],float); B,c0,L,U=f(0),f(1),f(5),f(6); L=np.maximum(L,-1e300);U=np.minimum(U,1e300); assert set(B)<={0.,1.} and all(U[B==1]>=1e300)
    return P,X,t,np.array(I),B,c0,np.array([k[2] for k in K]),np.array([k[3] for k in K]),np.array([k[4] for k in K]),L,U,np.array([k[7] for k in K])
def value(x,S):
    P,X,t,I,B,c0,C,A,Q,L,U,lin=S; v=c0+lin@x+(C*np.exp(-(A*(x-Q)**2).sum(2))).sum(1); g=L-v; return g[B==1].max(),max(0,(L-v)[B==0].max(),(v-U)[B==0].max())
if __name__=='__main__':
    nm=sys.argv[1]; eps=float(sys.argv[2]); tl=float(sys.argv[3]); S=setup(nm); P,X,t,I,B,c0,C,A,Q,L,U,lin=S; lo=np.array([P.lb[j] for j in X],float);hi=np.array([P.ub[j] for j in X],float); d=readsol(nm); best=None
    for f_,q in d.items():
        x=np.array(solx(P,q)); v,b=value(x[X],S); print(nm,f_,'value',v,'side viol',b,'x',x[X])
        if b<=1e-9 and (best is None or v<best[0]): best=(v,x[X])
    ub=best[0]-eps; sc=1/(hi-lo); LO=[lo];HI=[hi]
    while len(LO)<4000:                                  # breadth-first split into independent sub-boxes
        N=[];M=[]
        for a,b in zip(LO,HI):
            i=int(np.argmax((b-a)*sc)); a2=a.copy();b2=b.copy(); z=np.floor((a[i]+b[i])/2) if I[i] else (a[i]+b[i])/2; b2[i]=z; a2[i]=z+(1 if I[i] else 0); N+=[a,a2];M+=[b2,b]
        LO,HI=N,M
    LO=np.array(LO);HI=np.array(HI); rng=np.random.default_rng(0); o=rng.permutation(len(LO)); LO,HI=LO[o],HI[o]; t0=time.time(); tot=0; bad=0; i=0
    nb.set_num_threads(int(sys.argv[4]) if len(sys.argv)>4 else 3)
    while i<len(LO) and time.time()-t0<tl:
        s=slice(i,i+(16 if i<64 else 256)); cn=np.zeros(len(LO[s]),np.int64); wh=np.zeros_like(LO[s]); par(LO[s],HI[s],I,sc,B,c0,C,A,Q,L,U,lin,ub+1e-9,20_000_000,cn,wh); tot+=np.abs(cn).sum(); bad+=((cn<0)|(cn>20_000_000)).sum(); i=s.stop
        if bad: print('stuck near',wh[(cn<0)|(cn>20_000_000)][:2],[value(w,S) for w in wh[(cn<0)|(cn>20_000_000)][:2]]); break
    print(nm,'UB',best[0],'eps',eps,'boxes done %d/%d'%(min(i,len(LO)),len(LO)),'nodes',tot,'%.0fs'%(time.time()-t0),'PROVED' if i>=len(LO) and not bad else 'incomplete',flush=True)
    if i>=len(LO) and not bad:
        from ledger import rec; r=rec(nm,best[0]-eps-1e-9,'rigorous','box branch and bound with interval gradients, %d nodes (double precision, 1e-9 safety margin)'%tot); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','relgap','closed')})
EOF
for a in eg_int_s eg_disc_s eg_disc2_s; do perl -e 'alarm 112; exec @ARGV' .venv/bin/python eg_bb.py $a 3e-4 60 2 2>&1 | cut -c1-330 & done; wait
