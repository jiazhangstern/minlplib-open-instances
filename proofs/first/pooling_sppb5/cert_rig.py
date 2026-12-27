"""Rounding-safe certificate of a node (third check).  Same mathematics as cert_slow.py, but nothing depends on rounding margins:
1. exact(): from the stored multipliers (taken as exact binary numbers) the prices of the pooled flows, the count constant D0 and the loss budget are computed with fractions; prices are rounded up, D0 down.
   Flows with a guaranteed total of at most 1e-9 (chkin2.py) are not set to zero: their pool limit is 1e-9, and their price times 1e-9 is taken off D0.
2. weak(): the value of a box is the weak-duality value plus a bound of its whole rounding error,
   err = gamma*( |l|.|b| + sum_j (|c_j|+(|A|^T|l|)_j) * max(|lo_j|,|hi_j|) ),  gamma = 4*(columns+rows+50)*2^-53   (standard a-priori bound for sums and products; the factor 4 also covers the rounded products in the row data and in the limits of w).
3. tighten(): every limit is rounded outward; pool limits are widened by 1e-12 relative.
The node is closed only if the exact sum D0+sum(1-top) exceeds 17.  A leak in this argument would have to be in the mathematics, not in the arithmetic."""
import math
from fractions import Fraction as Fr
from bbc import *
import cert_slow
U=2.**-53; ZU=1e-9; CL=Fr(os.environ.get('CLAIM','2.3865'))          # claimed loss
up=lambda x: math.nextafter(float(x),math.inf); dn=lambda x: math.nextafter(float(x),-math.inf)
class PBR(cert_slow.PB):
    def __init__(s,*a,**k):
        super().__init__(*a,**k); s.h=s.h*(1+1e-12); s.K=s.K*(1-1e-12); s.aA0=abs(s.A0); s.maxerr=0.
        if s.lim is not None: s.lim=(s.lim[0]*(1-1e-12),s.lim[1]*(1+1e-12),s.lim[2]*(1-1e-12),s.lim[3]*(1+1e-12))
    def tighten(s,xl,xu,yl,yu):
        f,g=1+1e-14,1-1e-14
        for _ in range(6):
            o=(xu-xl).sum()+(yu-yl).sum()/s.cap
            with np.errstate(divide='ignore',invalid='ignore'):
                xu=np.minimum(xu,(np.where(yl[None]>0,s.h/yl[None],np.inf)*f).min(1)); yu=np.minimum(yu,(np.where(xl[:,None]>0,s.h/xl[:,None],np.inf)*f).min(0))
                xl=np.maximum(xl,(np.where(s.K>0,s.K/yu[None],0.)*g).max(1)); yl=np.maximum(yl,(np.where(s.K>0,s.K/xu[:,None],0.)*g).max(0))
            if not (np.isfinite(xl).all() and np.isfinite(yl).all()): return None          # a needed flow with a zero upper limit
            xu=np.minimum(xu,1-(xl.sum()-xl)+1e-13); xl=np.maximum(xl,1-(xu.sum()-xu)-1e-13); yu=np.minimum(yu,s.cap-(yl.sum()-yl)+1e-11)
            if (xl>xu+1e-9).any() or (yl>yu+1e-7).any(): return None
            xl=np.minimum(xl,xu); yl=np.minimum(yl,yu); xu=np.maximum(xu,0.); yu=np.maximum(yu,0.); xl=np.maximum(xl,0.); yl=np.maximum(yl,0.)
            if o-((xu-xl).sum()+(yu-yl).sum()/s.cap)<1e-6: break
        return xl,xu,yl,yu
    def weak(s,lam,lo,hi,box,kind,p):
        m=len(lam)-s.m0; kind,p=kind[:m],p[:m]; l0=np.where(s.eq,lam[:s.m0],np.maximum(lam[:s.m0],0)); l1=np.maximum(lam[s.m0:],0); E_,rh=s.rows(*box,kind,p); r=s.c-s.A0.T@l0-E_.T@l1; v=float(l0@s.b0+l1@rh+np.where(r>0,r*hi,r*lo).sum())
        mag=float(abs(l0)@abs(s.b0)+l1@abs(rh)+(abs(s.c)+s.aA0.T@abs(l0)+abs(E_).T@l1)@np.maximum(abs(lo),abs(hi))); e=4*(s.n+s.m0+m+50)*U*mag*1.01; s.maxerr=max(s.maxerr,e); return v+e
def exact(p,nd,d):
    """(D0 rounded down, prices P rounded up, S1, B1, Ts, Tr rounded down, classes) for the multipliers d; everything exact in between"""
    g=p.g; C,B1,rhs=caps(p,nd); nM=p.nM; k0=nM+1; T_=list(p.Tl); G=p.__dict__.setdefault('_x',None); p.R0=float(os.environ.get('RANGES','2.4'))          # the ranges must hold for a loss of at least E
    if G is None:          # exact data that does not depend on the node
        M=p.Mk; col=[[(int(M.indices[k]),Fr(float(M.data[k]))) for k in range(M.indptr[j],M.indptr[j+1])] for j in range(g.n)]; pi={int(r):Fr(float(v)) for r,v in zip(p.jp,p.pk)}; assert all(v>=0 for v in pi.values()); u=[Fr(float(v)) for v in p.uk]
        d_=[Fr(float(g.c[j]))+sum(v*pi[r] for r,v in col[j] if r in pi) for j in range(g.n)]; cap=[Fr(float(min(p.a.D['su'][g.P[j][0]],p.a.D['tu'][g.P[j][1]]))) for j in range(g.n)]; neg=sum((-x*c_ for x,c_ in zip(d_,cap) if x<0),Fr(0)); base=-sum(v*u[r] for r,v in pi.items())
        E=CL+Fr(LB)-base+neg; assert E<=Fr(p.R0); dp=[max(x,Fr(0)) for x in d_]          # sum d+.f + pi.s <= E for every point with loss <= CL (loss measured from LB)
        Tr={}
        for t,b in p.Tl.items():
            k=int(p.Tk[t])-1; r=Fr(float(b))-k*186; x=dn(r); assert k>=0 and 0<x<=186 and Fr(x)<=r and abs(x-p.Tr[t])<1e-9; Tr[t]=x
        for q in p.need: assert p.lo[q]>0
        G=p._x=(col,pi,u,dp,E,Tr); print('exact budget %.12f'%float(E),'correction for negative reduced costs %.2e'%float(neg),flush=True)
    col,pi,u,dp,E,Tr=G; be=min(Fr(float(d[nM])),Fr(0)); al=[min(Fr(float(d[r])),-be*pi.get(r,Fr(0))) for r in range(nM)]          # al_r+be*pi_r<=0 for the slacks
    sg=[max(Fr(float(x)),Fr(0)) for x in d[k0:k0+len(p.need)]]; ta=[max(Fr(float(x)),Fr(0)) for x in d[k0+len(p.need):k0+len(p.need)+len(T_)]]
    D0=sum((x*y for x,y in zip(al,u)),Fr(0))+be*E+sum((s_*int(rhs[q]) for s_,q in zip(sg,p.need)),Fr(0))+sum((t_*int(p.Tk[t]) for t_,t in zip(ta,T_)),Fr(0)); P=np.zeros_like(p.hi)
    for q in p.need: assert (rhs[q]==1 and B1[q]==p.lo[q]) or (rhs[q]==2 and B1[q]==p.lo[q]/2 and all(h[q]<=p.lo[q]/2 or q in A for (h,K),A in zip(C,list(nd.A)+[()])) and q in nd.split and not any(q in A for A in nd.A))
    for j in range(g.n):
        x=sum((al[r]*v for r,v in col[j]),be*dp[j])
        if j<g.nf:
            q=g.P[j]
            if p.hi[q]>0: P[q]=up(x)
            elif x>0: D0-=x*Fr(ZU)
        elif x>0: D0-=x*Fr(max(float(p.uz[j-g.nf]),ZU))
    S1=np.zeros_like(P); Ts=np.zeros(p.a.nT); TR=np.ones(p.a.nT)
    for q,x in zip(p.need,sg): S1[q]=float(x)
    for t,x in zip(T_,ta): Ts[t]=float(x); TR[t]=Tr[t]
    C2=[]
    for h,K in C: h=h.copy(); h[(p.hi<=0)&(p.kf>=0)]=ZU; C2.append((h,K))
    return dn(D0),P,S1,B1,Ts,TR,C2
def certify(p,nd,d,tl=900.,stat=None):
    m=len(nd.A); t0=time.time()
    if m>p.N: return True,{'why':'more than N designated pools'}
    assert p.N==17 and p.cap==186.; D0,P,S1,B1,Ts,TR,Cl=exact(p,nd,d); EX=extra(p,nd); rD=p.nM+1+len(p.need)+len(p.Tl); B=[PBR(P,S1,B1,Ts,TR,h,K,p.cap,ex) for (h,K),ex in zip(Cl,EX)]; [b.start() for b in B]; mult=np.array([1.]*m+[float(p.N-m)])
    tv=D0+float(np.sum(d[rD:rD+m]))-p.N; eps=min(.0011,.25*max(tv,.003)/p.N)
    while True:
        top=np.array([b.top for b in B]); er=max(b.maxerr for b in B); info={'nodes':sum(b.nodes for b in B),'t':time.time()-t0,'maxerr':er}
        if (top[:m]<-1e8).any(): return True,dict(info,why='a designated pool cannot exist')
        if (top<1e8).all():
            lb=Fr(D0)+sum((1-Fr(float(x)) for x in top[:m]),Fr(0))+(p.N-m)*(1-max(Fr(float(top[m])),Fr(0)))
            if lb>17+Fr(1,10**6): return True,dict(info,lb=float(lb))
        elif m==p.N and (top[:m]<1e8).all():          # no pool without a name: the last class does not count
            lb=Fr(D0)+sum((1-Fr(float(x)) for x in top[:m]),Fr(0))
            if lb>17+Fr(1,10**6): return True,dict(info,lb=float(lb))
        if time.time()-t0>tl: return False,dict(info,top=top.tolist())
        c=None
        for j,b in enumerate(B):
            if b.nodes==0 and b.heap: c=j; break
        if c is None:
            g=np.array([(top[j]-B[j].best)*mult[j]/(20.+B[j].nodes) if B[j].heap else -1 for j in range(m+1)]); c=int(g.argmax())
            if g[c]<0: return False,dict(info,why='all classes finished',top=top.tolist())
        b=B[c]
        if not hasattr(b,'best'):          # best true value of the class by the heuristic pricing (only steers the effort)
            h,K=Cl[c]; lev=1.-d[rD+c] if c<m else 0.; S2=np.where(K>0,bigof(P,S1,h,K,p.cap,lev),0.); V,XX,YY=pricex(P,S1,B1,S2,np.where(K>0,K,1.),h,p.cap,600,1,np.vstack([np.eye(p.a.nS)]+([x[None] for x,y in patterns(h,K,p.cap)[0]] if c<m else [])),40,Ts,TR,EX[c]); V=V-S2.sum(); V=[float(V[k]) for k in range(len(V)) if okw(h,K,EX[c],np.outer(XX[k],YY[k]))]; b.best=max([lev]+V)
        b.work(b.best+eps,1 if b.nodes==0 else 60)
