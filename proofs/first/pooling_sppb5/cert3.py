"""Guaranteed upper bound for the value of one pool at given prices:  max sum_it [P x_i y_t + S1 min(1, x_i y_t/B1)] + sum_t Ts min(1, y_t/Tr)  over x>=0, sum x=1, y>=0, sum y<=cap, K<=x_i y_t<=h.
Branch and bound over boxes of x and y; in every box a McCormick LP with the products sum_i w_it=y_t and sum_t w_it<=cap x_i, rows added when violated.  The value used for a box is recomputed from the LP's row multipliers by weak duality over the box of all variables (any multipliers of the right sign give a valid bound), so an inaccurate LP can only make it weaker."""
from bbc import *
ZUB=1e-9          # guaranteed limit for the flows treated as zero (chkin.py)
CAPR=int(os.environ.get('CAPR','1')); RED=1; WARM=True; MR=12; COLS=True; CARRY=False; NCUT=80
@nb.njit(cache=True)
def rows_nb(kind,p,xl,xu,yl,yu,I,J,oy,ow,nT,cap):          # valid rows a.v<=b (CSR, order kept).  kind 0-3 McCormick for product p; 4,5 capacity slack times a bound of source p
    m=len(kind); nz=0
    for r in range(m): nz+=3 if kind[r]<4 else 1+2*nT
    st=np.zeros(m+1,np.int32); ix=np.empty(nz,np.int32); va=np.empty(nz); rh=np.empty(m); k=0
    for r in range(m):
        c=kind[r]; q=p[r]; st[r]=k
        if c<4:
            i=I[q]; t=J[q]
            if c==0: a=xl[i]; b=yl[t]; s=1.
            elif c==1: a=xu[i]; b=yu[t]; s=1.
            elif c==2: a=xl[i]; b=yu[t]; s=-1.
            else: a=xu[i]; b=yl[t]; s=-1.
            ix[k]=i; va[k]=s*b; ix[k+1]=oy+t; va[k+1]=s*a; ix[k+2]=ow+q; va[k+2]=-s; rh[r]=s*a*b; k+=3
        else:
            s=1. if c==5 else -1.; x=xu[q] if c==5 else xl[q]; ix[k]=q; va[k]=s*cap; k+=1
            for t in range(nT): ix[k]=oy+t; va[k]=s*x; k+=1
            for t in range(nT): ix[k]=ow+q*nT+t; va[k]=-s; k+=1
            rh[r]=s*x*cap
    st[m]=k; return st,ix,va,rh
@nb.njit(cache=True)
def weak_nb(lam,eq,b0,Ap,Ai,Ax,st,ix,va,rh,c,lo,hi):          # weak duality with the sign-corrected multipliers: valid upper bound for max c.v over the box and the rows
    m0=len(b0); r=c.copy(); z=0.
    for i in range(m0):
        l=lam[i]
        if not eq[i] and l<0: l=0.
        if l!=0.:
            z+=l*b0[i]
            for k in range(Ap[i],Ap[i+1]): r[Ai[k]]-=l*Ax[k]
    for i in range(len(lam)-m0):
        l=lam[m0+i]
        if l>0.:
            z+=l*rh[i]
            for k in range(st[i],st[i+1]): r[ix[k]]-=l*va[k]
    for j in range(len(r)): z+=r[j]*hi[j] if r[j]>0 else r[j]*lo[j]
    return z
@nb.njit(cache=True)
def redc_nb(lam,eq,b0,Ap,Ai,Ax,st,ix,va,rh,c,lo,hi,cut,xl,xu,yl,yu):          # points of the box with value > cut satisfy these smaller bounds (reduced costs of the weak-duality bound)
    m0=len(b0); r=c.copy(); z=0.
    for i in range(m0):
        l=lam[i]
        if not eq[i] and l<0: l=0.
        if l!=0.:
            z+=l*b0[i]
            for k in range(Ap[i],Ap[i+1]): r[Ai[k]]-=l*Ax[k]
    for i in range(len(rh)):
        l=lam[m0+i]
        if l>0.:
            z+=l*rh[i]
            for k in range(st[i],st[i+1]): r[ix[k]]-=l*va[k]
    for j in range(len(r)): z+=r[j]*hi[j] if r[j]>0 else r[j]*lo[j]
    g=z-cut+1e-7; xl=xl.copy(); xu=xu.copy(); yl=yl.copy(); yu=yu.copy(); n=0; S=len(xl)
    if g<=0: return 0,xl,xu,yl,yu
    for j in range(S+len(yl)):
        if abs(r[j])<1e-9: continue
        L,U=(xl,xu) if j<S else (yl,yu); k=j if j<S else j-S; d=g/abs(r[j])
        if d>=U[k]-L[k]: continue
        if r[j]>0: L[k]=U[k]-d
        else: U[k]=L[k]+d
        n+=1
    return n,xl,xu,yl,yu
@nb.njit(cache=True)
def tight_nb(xl,xu,yl,yu,h,K,cap):
    xl=xl.copy(); xu=xu.copy(); yl=yl.copy(); yu=yu.copy(); S,T=h.shape
    for it in range(6):
        o=(xu-xl).sum()+(yu-yl).sum()/cap
        for i in range(S):
            for t in range(T):
                if yl[t]>0 and h[i,t]/yl[t]<xu[i]: xu[i]=h[i,t]/yl[t]
                if xl[i]>0 and h[i,t]/xl[i]<yu[t]: yu[t]=h[i,t]/xl[i]
        for i in range(S):
            for t in range(T):
                if K[i,t]>0:
                    if yu[t]<=0 or xu[i]<=0: return False,xl,xu,yl,yu
                    if K[i,t]/yu[t]>xl[i]: xl[i]=K[i,t]/yu[t]
                    if K[i,t]/xu[i]>yl[t]: yl[t]=K[i,t]/xu[i]
        s=xl.sum()
        for i in range(S): xu[i]=min(xu[i],1-(s-xl[i]))
        s=xu.sum()
        for i in range(S): xl[i]=max(xl[i],1-(s-xu[i]))
        s=yl.sum()
        for t in range(T): yu[t]=min(yu[t],cap-(s-yl[t]))
        for i in range(S):
            if xl[i]>xu[i]+1e-9: return False,xl,xu,yl,yu
            if xl[i]>xu[i]: xl[i]=xu[i]
        for t in range(T):
            if yl[t]>yu[t]+1e-7: return False,xl,xu,yl,yu
            if yl[t]>yu[t]: yl[t]=yu[t]
        if o-((xu-xl).sum()+(yu-yl).sum()/cap)<1e-6: break
    return True,xl,xu,yl,yu
@nb.njit(cache=True)
def viol_nb(X,Y,W,xl,xu,yl,yu,wt,cap,capr,top):          # most violated rows
    S,T=len(X),len(Y); n=S*T; sc=np.empty(n); kb=np.empty(n,np.int64)
    for i in range(S):
        for t in range(T):
            q=i*T+t; w=W[q]; v0=yl[t]*X[i]+xl[i]*Y[t]-xl[i]*yl[t]-w; v1=yu[t]*X[i]+xu[i]*Y[t]-xu[i]*yu[t]-w; v2=w-yu[t]*X[i]-xl[i]*Y[t]+xl[i]*yu[t]; v3=w-yl[t]*X[i]-xu[i]*Y[t]+xu[i]*yl[t]; k=0; v=v0
            if v1>v: v=v1; k=1
            if v2>v: v=v2; k=2
            if v3>v: v=v3; k=3
            sc[q]=v*wt[q] if v>=1e-6 else 0.; kb[q]=k
    o=np.argsort(-sc)[:top]; m=0
    while m<len(o) and sc[o[m]]>1e-6: m+=1
    kk=[int(kb[q]) for q in o[:m]]; pp=[int(q) for q in o[:m]]
    if capr:
        sl=cap-Y.sum()
        if sl>1e-6:
            for i in range(S):
                wi=0.
                for t in range(T): wi+=W[i*T+t]
                if xl[i]>0 and wi+xl[i]*sl-cap*X[i]>1e-5: kk.append(4); pp.append(i)
                if cap*X[i]-wi-xu[i]*sl>1e-5: kk.append(5); pp.append(i)
    return np.array(kk+[0])[:-1],np.array(pp+[0])[:-1]
class PB:
    def __init__(s,P,S1,B1,Ts,Tr,h,K,cap,ex=None):          # ex: limits (xl,xu,yl,yu) on shares and deliveries. Then nothing may be rescaled: all sources stay in (sum x=1 and sum_i w_it=y_t hold exactly), only terminals without a positive price and without a lower limit are left out (their deliveries only use capacity)
        s.lim=None
        S,T=P.shape; pos=(P>0)|(S1>0)|(K>0); posT=(Ts>0)
        s.T=np.where(pos.any(0)|posT)[0]; s.S=np.where(pos.any(1)|(posT.any()))[0]          # a terminal or source without any positive price can be left out (rescale to sum x=1)
        if ex is not None: s.T=np.where(pos.any(0)|posT|(ex[2]>0))[0]; s.S=np.arange(S); s.lim=(ex[0],ex[1],ex[2][s.T],ex[3][s.T])
        ix=np.ix_(s.S,s.T); s.P,s.S1,s.B1,s.h,s.K=P[ix],S1[ix],B1[ix],h[ix],K[ix]; s.Ts,s.Tr=Ts[s.T],Tr[s.T]; s.cap=cap; s.nS,s.nT=len(s.S),len(s.T)
        s.np_=s.nS*s.nT; s.ci,s.ct=np.where(s.S1>0); s.cT=np.where(s.Ts>0)[0]; s.ox,s.oy,s.ow=0,s.nS,s.nS+s.nT; s.os=s.ow+s.np_; s.oT=s.os+len(s.ci); s.n=s.oT+len(s.cT)
        s.c=np.r_[np.zeros(s.nS+s.nT),s.P.ravel(),s.S1[s.ci,s.ct],s.Ts[s.cT]]; s.nlp=0; s.bad=0; s.heap=None; s.heur=None; s.found=(-1e9,None,None)
        I,J=np.divmod(np.arange(s.np_),s.nT); s.I,s.J=I,J
        # fixed rows  A v <= b (equalities as pairs through free-sign multipliers)
        r=[];c=[];v=[];b=[];eq=[]
        def row(cs,vs,rhs,e): r.extend([len(b)]*len(cs)); c.extend(cs); v.extend(vs); b.append(rhs); eq.append(e)
        row(range(s.nS),[1.]*s.nS,1.,True); row(range(s.oy,s.oy+s.nT),[1.]*s.nT,cap,False)
        for t in range(s.nT): row([s.oy+t]+[s.ow+i*s.nT+t for i in range(s.nS)],[-1.]+[1.]*s.nS,0.,True)
        for i in range(s.nS): row([i]+[s.ow+i*s.nT+t for t in range(s.nT)],[-cap]+[1.]*s.nT,0.,False)
        for j,(i,t) in enumerate(zip(s.ci,s.ct)): row([s.os+j,s.ow+i*s.nT+t],[s.B1[i,t],-1.],0.,False)
        for j,t in enumerate(s.cT): row([s.oT+j,s.oy+t],[s.Tr[t],-1.],0.,False)
        s.A0=sp.csr_matrix((v,(r,c)),shape=(len(b),s.n)); s.b0=np.array(b); s.eq=np.array(eq); s.m0=len(b); s.lo0=np.where(s.eq,s.b0,-1e30); s.wt=.02+abs(s.P.ravel())+s.S1.ravel()/s.B1.ravel()
    def tighten(s,xl,xu,yl,yu):          # bounds implied by the product bounds; None if empty
        ok,*b=tight_nb(xl,xu,yl,yu,s.h,s.K,s.cap); return tuple(b) if ok else None
    def rows(s,xl,xu,yl,yu,kind,p): return rows_nb(np.asarray(kind,np.int64),np.asarray(p,np.int64),xl,xu,yl,yu,s.I,s.J,s.oy,s.ow,s.nT,s.cap)
    def lp(s,box,rows,target,maxr=12):          # returns valid upper bound, point, rows with multipliers
        xl,xu,yl,yu=box; wl=np.maximum(s.K,xl[:,None]*yl[None]).ravel(); wu=np.minimum(s.h,xu[:,None]*yu[None]).ravel(); wu=np.maximum(wu,wl); lo=np.r_[xl,yl,wl,np.zeros(s.n-s.os)]; hi=np.r_[xu,yu,wu,np.ones(s.n-s.os)]; kind,p=rows[:2]; best=1e9; x=None; bas=rows[2] if WARM and len(rows)>2 else None
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); st_,ix_,va_,rh=E=s.rows(xl,xu,yl,yu,kind,p); m=len(kind); lp.num_col_=s.n; lp.num_row_=s.m0+m; lp.col_cost_=-s.c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=np.r_[s.lo0,np.full(m,-1e30)]; lp.row_upper_=np.r_[s.b0,rh]; lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=np.r_[s.A0.indptr,s.A0.indptr[-1]+st_[1:]]; lp.a_matrix_.index_=np.r_[s.A0.indices,ix_]; lp.a_matrix_.value_=np.r_[s.A0.data,va_]; H.passModel(lp)
        if bas is not None:
            b_=highspy.HighsBasis(); b_.col_status=bas[0]; b_.row_status=bas[1]; b_.valid=True; H.setBasis(b_)
        for rnd in range(maxr):
            H.run(); s.nlp+=1; st=H.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible:          # accepted only with a multiplier vector that proves it by weak duality (objective 0)
                ok=s.ray(H,lo,hi,E)
                if not ok: H.clearSolver(); H.setOptionValue('presolve','off'); H.setOptionValue('simplex_strategy',1); H.run(); ok=s.ray(H,lo,hi,E)
                if ok: return ('inf',None,(kind,p))
                s.bad+=1; return best,None,(kind,p)
            if st!=highspy.HighsModelStatus.kOptimal: break
            S_=H.getSolution(); x=np.array(S_.col_value); lam=-np.array(S_.row_dual); full=s.weak(lam,lo,hi,E); best=min(best,full)
            if best<target: break
            kk,pp=viol_nb(x[:s.nS],x[s.oy:s.ow],x[s.ow:s.os],xl,xu,yl,yu,s.wt,s.cap,CAPR,NCUT)
            if not len(kk): break
            st_,ix_,va_,rh_=s.rows(xl,xu,yl,yu,kk,pp); m2=len(kk); H.addRows(m2,np.full(m2,-1e30),rh_,len(ix_),st_[:-1],ix_,va_); kind=np.r_[kind,kk]; p=np.r_[p,pp]; E=(np.r_[E[0],E[0][-1]+st_[1:]],np.r_[E[1],ix_],np.r_[E[2],va_],np.r_[E[3],rh_])
            if (rnd>=2 and last-best<.02*(best-target)) or rnd+1>=MR: break
            last=best
        if x is None: keep=(kind,p)
        elif WARM:          # rows that are not basic stay, with the basis; the rows added last go to the children as basic rows
            b_=H.getBasis(); rs=np.array([int(q) for q in b_.row_status[s.m0:]]); g=rs!=1
            if CARRY: g[len(lam)-s.m0:]=True
            rl=list(b_.row_status); keep=(kind[g],p[g],(b_.col_status,rl[:s.m0]+[rl[s.m0+q] for q in np.where(g)[0]]))
        else: n_=len(lam)-s.m0; g=np.r_[abs(lam[s.m0:])>1e-9,np.full(len(kind)-n_,CARRY)]; keep=(kind[g],p[g])
        s.red=None
        if RED and x is not None and len(lam)==s.m0+len(E[3]) and best>target:
            n_,*b_=redc_nb(lam,s.eq,s.b0,s.A0.indptr,s.A0.indices,s.A0.data,*E,s.c,lo,hi,target,xl,xu,yl,yu)
            if n_: s.red=b_
        return best,x,keep
    def ray(s,H,lo,hi,E):
        try: r_=H.getDualRay()
        except Exception: return False
        v=np.array(r_[-1] if isinstance(r_,(tuple,list)) else r_,float)
        if v.size!=s.m0+len(E[3]) or not np.isfinite(v).all(): return False
        c=s.c; s.c=np.zeros(s.n)
        try: z=min(s.weak(g*v/max(abs(v).max(),1e-300),lo,hi,E) for g in (1.,-1.))
        finally: s.c=c
        return z<-1e-7
    def weak(s,lam,lo,hi,E): return float(weak_nb(lam,s.eq,s.b0,s.A0.indptr,s.A0.indices,s.A0.data,*E,s.c,lo,hi))
    def value(s,x,y):
        w=x[:,None]*y[None]; return float((s.P*w).sum()+(s.S1*np.minimum(1,w/s.B1)).sum()+(s.Ts*np.minimum(1,y/s.Tr)).sum())
    def start(s):
        if not s.nS or not s.nT: assert not (s.K>0).any(); s.heap=[]; s.cnt=1; s.nodes=0; s.low=s.top=0.; return          # no positive price at all (only possible for the pools without a name): the value is at most 0
        b=s.tighten(np.zeros(s.nS),np.ones(s.nS),np.zeros(s.nT),np.minimum(s.cap,s.h.sum(0))) if s.lim is None else s.tighten(s.lim[0].copy(),np.minimum(1.,s.lim[1]),s.lim[2].copy(),np.minimum(s.cap,s.lim[3])); s.heap=[] if b is None else [(-1e9,0,b,(np.zeros(0,int),np.zeros(0,int)))]; s.cnt=1; s.nodes=0; s.low=-1e9; s.top=1e9 if s.heap else -1e9
    def work(s,target,nn,seed=None):          # nn more boxes; boxes with bound<=target are closed; s.top is a valid upper bound afterwards
        for _ in range(nn):
            if not s.heap: break
            pb,_,box,rows=heapq.heappop(s.heap); s.nodes+=1; best,x,rows=s.lp(box,rows,target)
            if best=='inf': continue
            best=min(best,-pb)          # the parent's bound stays valid
            if best<=target: s.low=max(s.low,best); continue
            if s.red is not None:          # the points cut off have a value of at most target
                s.low=max(s.low,target); box=s.tighten(*s.red)
                if box is None: continue
            if x is not None and s.heur is not None: s.heur(x[:s.nS])
            xl,xu,yl,yu=box
            if x is None: ky=(yu-yl).argmax(); kx=(xu-xl).argmax(); byy=(yu-yl)[ky]/s.cap>=(xu-xl)[kx]; vy=.5*(yl+yu)[ky]; vx=.5*(xl+xu)[kx]
            else:
                X,Y,W=x[:s.nS],x[s.oy:s.ow],x[s.ow:s.os].reshape(s.nS,s.nT); E=abs(W-X[:,None]*Y[None])*(.01+abs(s.P)+s.S1/s.B1); et=E.sum(0)*(yu-yl>1e-7); ei=E.sum(1)*(xu-xl>1e-9); ky=et.argmax(); kx=ei.argmax(); byy=et[ky]>=ei[kx]; vy,vx=Y[ky],X[kx]
            if byy: v=min(max(vy,yl[ky]+.2*(yu-yl)[ky]),yu[ky]-.2*(yu-yl)[ky]); m=np.arange(s.nT)==ky; ch=[(xl,xu,yl,np.where(m,v,yu)),(xl,xu,np.where(m,v,yl),yu)]
            else: v=min(max(vx,xl[kx]+.2*(xu-xl)[kx]),xu[kx]-.2*(xu-xl)[kx]); m=np.arange(s.nS)==kx; ch=[(xl,np.where(m,v,xu),yl,yu),(np.where(m,v,xl),xu,yl,yu)]
            for q in ch:
                q=s.tighten(*q)
                if q is not None: heapq.heappush(s.heap,(-best,s.cnt,q,rows)); s.cnt+=1
        s.top=max(s.low,-s.heap[0][0]) if s.heap else s.low; return s.top
    def bound(s,target,tl=60.):
        t0=time.time(); s.start()
        while s.heap and time.time()-t0<tl: s.work(target,50)
        return s.top,{'nodes':s.nodes,'open':len(s.heap),'t':time.time()-t0,'bad':s.bad}
def prices(p,nd,d):          # prices per class from the master's row duals (signs corrected)
    C,B1,rhs=caps(p,nd); m=len(nd.A); nM=p.nM; T_=list(p.Tl); d=d.copy(); P=np.full_like(p.hi,-1e3); o_=p.kf>=0; P[o_]=(d[:nM+1]@p.F)[p.kf[o_]]; P[p.hi<=0]=0.; S1=np.zeros_like(P)
    for j,q in enumerate(p.need): S1[q]=max(d[nM+1+j],0.)
    Ts=np.zeros(p.a.nT)
    for j,t in enumerate(T_): Ts[t]=max(d[nM+1+len(p.need)+j],0.)
    rD=nM+1+len(p.need)+len(T_); return P,S1,B1,Ts,C,[d[rD+c] for c in range(m)]
def safe(p,nd,d):          # makes the row multipliers valid and returns (them, constant D0): number of pools >= D0 + sum_l (1 - V(l))
    """All pools: 1 = [1-V]+V.  With W the pooled and Z the direct flows, rows Mk(W+Z)+s=uk, s>=0, budget d.W+dz.Z+pk.s<=eps, cuts >= rhs."""
    C,B1,rhs=caps(p,nd); nM=p.nM; d=d.copy(); g=p.g; al=d[:nM]; be=min(d[nM],0.); pr=np.zeros(nM); pr[p.jp]=p.pk; al=np.minimum(al,-be*pr); T_=list(p.Tl); k0=nM+1; sg=np.maximum(d[k0:k0+len(p.need)],0.); ta=np.maximum(d[k0+len(p.need):k0+len(p.need)+len(T_)],0.); d[:nM]=al; d[nM]=be; d[k0:k0+len(p.need)]=sg; d[k0+len(p.need):k0+len(p.need)+len(T_)]=ta
    hz=np.where(p.uz>0,p.uz,ZUB); rz=p.Mk[:,g.nf:].T@al+be*p.d[g.nf:]
    D0=al@p.uk+be*p.eps+sum(s_*rhs[q] for s_,q in zip(sg,p.need))+sum(t_*p.Tk[t] for t_,t in zip(ta,T_))-np.maximum(rz,0.)@hz; zp=[k for k in p.zero if k<g.nf]; pz=p.Mk[:,zp].T@al+be*p.d[zp]; D0-=np.maximum(pz,0.).sum()*ZUB; return d,float(D0)
def certify(p,nd,d,tl=5.,eps=.0015,tl2=40.):          # True if the node cannot hold a solution with at most N pools
    d,D0=safe(p,nd,d); P,S1,B1,Ts,Cl,_=prices(p,nd,d); m=len(nd.A); t0=time.time(); rD=p.nM+1+len(p.need)+len(p.Tl); tv=D0+d[rD:rD+m].sum(); H_=[(0.,-1e9)]; eps=min(eps,.3*max(tv-p.N,.003)/p.N)
    if m>p.N: return True,{'why':'more than N designated pools'}
    EX=extra(p,nd)
    B=[PB(P,S1,B1,Ts,p.Tr,h,K,p.cap,ex) for (h,K),ex in zip(Cl,EX)]; [b.start() for b in B]; mult=np.array([1.]*m+[float(p.N-m)]); lev=np.zeros(m+1)
    val=np.array([max(-1.,sum(0. for _ in ()) ) for b in B])          # known values are not needed: work always goes to the class with the largest share
    while True:
        top=np.array([b.top for b in B]); 
        if (top[:m]<-1e8).any(): return True,{'why':'a designated pool cannot exist','class':int(top[:m].argmin()),'nodes':[b.nodes for b in B],'t':time.time()-t0,'bad':sum(b.bad for b in B)}
        lb=D0+(1-top[:m]).sum()+(p.N-m)*(1-max(top[m],0.)); 
        if lb>p.N+1e-4: return True,{'lb':lb,'nodes':[b.nodes for b in B],'t':time.time()-t0,'bad':sum(b.bad for b in B)}
        el=time.time()-t0; H_.append((el,lb)); stop=el>tl2
        if el>tl and not stop:          # expected time from the progress between el/2 and el (gap ~ time^-a)
            l1=next(l for e_,l in reversed(H_) if e_<=el/2); need=tv-p.N-1e-4; g1,g2=tv-l1,tv-lb; stop=need<=0 or g2>=.999*g1 or el*2**(np.log(need/g2)/np.log(g2/g1))>tl2
        if stop: return False,{'lb':lb,'nodes':[b.nodes for b in B],'t':el,'top':top.tolist()}
        # next class: not started first, then the largest possible gain (distance to the best true value known in the class)
        c=None
        for j,b in enumerate(B):
            if b.nodes==0 and b.heap: c=j; break
        if c is None:
            g=np.array([(top[j]-B[j].best)*mult[j]/(20.+B[j].nodes) if B[j].heap else -1 for j in range(m+1)]); c=int(g.argmax())
            if g[c]<0: return False,{'lb':lb,'why':'all classes finished','nodes':[b.nodes for b in B],'top':top.tolist()}
        b=B[c]
        if not hasattr(b,'best'):          # best true value in this class, by the heuristic pricing (only steers the effort)
            h,K=Cl[c]; KK=np.where(K>0,K,1.); lev=1.-d[rD+c] if c<m else 1.; b.lev=lev; S2=np.where(K>0,bigof(P,S1,h,K,p.cap,lev),0.); gx=[x[None] for x,y in patterns(h,K,p.cap)[0]] if c<m else []; V,XX,YY=pricex(P,S1,B1,S2,KK,h,p.cap,600,1,np.vstack([np.eye(p.a.nS)]+gx),40,Ts,p.Tr,EX[c]); k=int(V.argmax()); b.found=(-1e9,None,None)
            def feas(x_,y_,h=h,K=K,ex=EX[c]): return okw(h,K,ex,np.outer(x_,y_))          # the same test as in the master
            if feas(XX[k],YY[k]): b.found=(float(V[k]-S2.sum()),XX[k],YY[k])
            def heur(X,b=b,h=h,S2=S2,KK=KK,feas=feas,c=c):          # local search from the solution of a box
                x_=np.zeros(p.a.nS); x_[b.S]=np.maximum(X,0.); 
                if x_.sum()<=0: return
                v_,x_,y_=altx(P,S1,B1,S2,KK,h,p.cap,x_/x_.sum(),25,Ts,p.Tr,EX[c])
                if v_-S2.sum()>b.found[0]+1e-6 and feas(x_,y_): b.found=(float(v_-S2.sum()),x_.copy(),y_.copy())
            b.heur=heur; b.best=max(lev if c<m else 0.,b.found[0])          # no more than the level the multipliers ask for
        b.best=max(b.best,b.found[0])
        if COLS and b.found[0]>b.lev+min(.002,.08*max(tv-p.N,0.)) and sum(mult[j]*max(0.,q.found[0]-q.lev) for j,q in enumerate(B) if hasattr(q,'lev'))>.4*(tv-p.N): return False,{'lb':lb,'nodes':[b.nodes for b in B],'t':el,'top':top.tolist(),'newcol':[(b.found[1],b.found[2]) for b in B if b.found[1] is not None and b.found[0]>getattr(b,'lev',1e9)+min(.001,.03*max(tv-p.N,0.))]}
        b.work(b.best+eps,1 if b.nodes==0 else 60)
