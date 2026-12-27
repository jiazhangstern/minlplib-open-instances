"""Guaranteed upper bound for the value of one pool at given prices:  max sum_it [P x_i y_t + S1 min(1, x_i y_t/B1)] + sum_t Ts min(1, y_t/Tr)  over x>=0, sum x=1, y>=0, sum y<=cap, K<=x_i y_t<=h.
Branch and bound over boxes of x and y; in every box a McCormick LP with the products sum_i w_it=y_t and sum_t w_it<=cap x_i, rows added when violated.  The value used for a box is recomputed from the LP's row multipliers by weak duality over the box of all variables (any multipliers of the right sign give a valid bound), so an inaccurate LP can only make it weaker."""
from bbc import *
ZUB=1e-9          # guaranteed limit for the flows treated as zero (chkin.py)
CAPR=int(os.environ.get('CAPR','1'))
class PB:
    def __init__(s,P,S1,B1,Ts,Tr,h,K,cap,ex=None):          # ex: limits (xl,xu,yl,yu) on shares and deliveries. Then nothing may be rescaled: all sources stay in (sum x=1 and sum_i w_it=y_t hold exactly), only terminals without a positive price and without a lower limit are left out (their deliveries only use capacity)
        s.lim=None
        S,T=P.shape; pos=(P>0)|(S1>0)|(K>0); posT=(Ts>0)
        s.T=np.where(pos.any(0)|posT)[0]; s.S=np.where(pos.any(1)|(posT.any()))[0]          # a terminal or source without any positive price can be left out (rescale to sum x=1)
        if ex is not None: s.T=np.where(pos.any(0)|posT|(ex[2]>0))[0]; s.S=np.arange(S); s.lim=(ex[0],ex[1],ex[2][s.T],ex[3][s.T])
        ix=np.ix_(s.S,s.T); s.P,s.S1,s.B1,s.h,s.K=P[ix],S1[ix],B1[ix],h[ix],K[ix]; s.Ts,s.Tr=Ts[s.T],Tr[s.T]; s.cap=cap; s.nS,s.nT=len(s.S),len(s.T)
        s.np_=s.nS*s.nT; s.ci,s.ct=np.where(s.S1>0); s.cT=np.where(s.Ts>0)[0]; s.ox,s.oy,s.ow=0,s.nS,s.nS+s.nT; s.os=s.ow+s.np_; s.oT=s.os+len(s.ci); s.n=s.oT+len(s.cT)
        s.c=np.r_[np.zeros(s.nS+s.nT),s.P.ravel(),s.S1[s.ci,s.ct],s.Ts[s.cT]]; s.nlp=0; s.bad=0; s.heap=None
        I,J=np.divmod(np.arange(s.np_),s.nT); s.I,s.J=I,J
        # fixed rows  A v <= b (equalities as pairs through free-sign multipliers)
        r=[];c=[];v=[];b=[];eq=[]
        def row(cs,vs,rhs,e): r.extend([len(b)]*len(cs)); c.extend(cs); v.extend(vs); b.append(rhs); eq.append(e)
        row(range(s.nS),[1.]*s.nS,1.,True); row(range(s.oy,s.oy+s.nT),[1.]*s.nT,cap,False)
        for t in range(s.nT): row([s.oy+t]+[s.ow+i*s.nT+t for i in range(s.nS)],[-1.]+[1.]*s.nS,0.,True)
        for i in range(s.nS): row([i]+[s.ow+i*s.nT+t for t in range(s.nT)],[-cap]+[1.]*s.nT,0.,False)
        for j,(i,t) in enumerate(zip(s.ci,s.ct)): row([s.os+j,s.ow+i*s.nT+t],[s.B1[i,t],-1.],0.,False)
        for j,t in enumerate(s.cT): row([s.oT+j,s.oy+t],[s.Tr[t],-1.],0.,False)
        s.A0=sp.csr_matrix((v,(r,c)),shape=(len(b),s.n)); s.b0=np.array(b); s.eq=np.array(eq); s.m0=len(b)
    def tighten(s,xl,xu,yl,yu):          # bounds implied by the product bounds; None if empty
        for _ in range(6):
            o=(xu-xl).sum()+(yu-yl).sum()/s.cap
            with np.errstate(divide='ignore',invalid='ignore'):
                xu=np.minimum(xu,np.where(yl[None]>0,s.h/yl[None],np.inf).min(1)); yu=np.minimum(yu,np.where(xl[:,None]>0,s.h/xl[:,None],np.inf).min(0))
                xl=np.maximum(xl,np.where(s.K>0,s.K/yu[None],0.).max(1)); yl=np.maximum(yl,np.where(s.K>0,s.K/xu[:,None],0.).max(0))
            xu=np.minimum(xu,1-(xl.sum()-xl)); xl=np.maximum(xl,1-(xu.sum()-xu)); yu=np.minimum(yu,s.cap-(yl.sum()-yl))
            if (xl>xu+1e-9).any() or (yl>yu+1e-7).any() or not np.isfinite(xl).all() or not np.isfinite(yl).all(): return None
            xl=np.minimum(xl,xu); yl=np.minimum(yl,yu)
            if o-((xu-xl).sum()+(yu-yl).sum()/s.cap)<1e-6: break
        return xl,xu,yl,yu
    def rows(s,xl,xu,yl,yu,kind,p):          # valid rows a.v<=b as CSR (order kept).  kind 0-3 McCormick for product p; 4,5 capacity slack times the bounds of source p
        kind=np.asarray(kind,int); p=np.asarray(p,int); m=len(kind); g=kind<4; r=np.where(g)[0]; q=p[g]; k=kind[g]; i,t=s.I[q],s.J[q]; a,A,b,B=xl[i],xu[i],yl[t],yu[t]; rhs=np.zeros(m)
        if len(r): cx=np.choose(k,[b,B,-B,-b]); cy=np.choose(k,[a,A,-a,-A]); cw=np.choose(k,[-1.,-1.,1.,1.]); rhs[r]=np.choose(k,[a*b,A*B,-a*B,-A*b]); R=[r,r,r]; C=[i,s.oy+t,s.ow+q]; V=[cx,cy,cw]
        else: R,C,V=[],[],[]
        for r_ in np.where(~g)[0]:
            i=p[r_]; T=np.arange(s.nT)
            if kind[r_]==4: x=xl[i]; R+=[[r_],np.full(s.nT,r_),np.full(s.nT,r_)]; C+=[[i],s.oy+T,s.ow+i*s.nT+T]; V+=[[-s.cap],np.full(s.nT,-x),np.ones(s.nT)]; rhs[r_]=-x*s.cap
            else: x=xu[i]; R+=[[r_],np.full(s.nT,r_),np.full(s.nT,r_)]; C+=[[i],s.oy+T,s.ow+i*s.nT+T]; V+=[[s.cap],np.full(s.nT,x),-np.ones(s.nT)]; rhs[r_]=x*s.cap
        if not m: return sp.csr_matrix((0,s.n)),rhs
        return sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(m,s.n)),rhs
    def lp(s,box,rows,target,maxr=12):          # returns valid upper bound, point, rows with multipliers
        xl,xu,yl,yu=box; wl=np.maximum(s.K,xl[:,None]*yl[None]).ravel(); wu=np.minimum(s.h,xu[:,None]*yu[None]).ravel(); wu=np.maximum(wu,wl); lo=np.r_[xl,yl,wl,np.zeros(s.n-s.os)]; hi=np.r_[xu,yu,wu,np.ones(s.n-s.os)]; kind,p=rows; best=1e9; x=None
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('random_seed',4711); lp=highspy.HighsLp(); E_,rh=s.rows(xl,xu,yl,yu,kind,p); m=len(kind); A=sp.vstack([s.A0,E_]).tocsc(); lp.num_col_=s.n; lp.num_row_=A.shape[0]; lp.col_cost_=-s.c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=np.r_[np.where(s.eq,s.b0,-1e30),np.full(m,-1e30)]; lp.row_upper_=np.r_[s.b0,rh]; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; H.passModel(lp)
        for rnd in range(maxr):
            H.run(); s.nlp+=1; st=H.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible:          # accepted only with a multiplier vector that proves it by weak duality (objective 0)
                ok=s.ray(H,lo,hi,box,kind,p)
                if not ok: H.clearSolver(); H.setOptionValue('presolve','off'); H.setOptionValue('simplex_strategy',1); H.run(); ok=s.ray(H,lo,hi,box,kind,p)
                if ok: return ('inf',None,(kind,p))
                s.bad+=1; return best,None,(kind,p)
            if st!=highspy.HighsModelStatus.kOptimal: break
            S_=H.getSolution(); x=np.array(S_.col_value); lam=-np.array(S_.row_dual); full=s.weak(lam,lo,hi,box,kind,p); best=min(best,full)
            if best<target: break
            X,Y,W=x[:s.nS],x[s.oy:s.ow],x[s.ow:s.os]; cur=X[s.I]*Y[s.J]; a,A_,b,B=xl[s.I],xu[s.I],yl[s.J],yu[s.J]; vi=np.stack([b*X[s.I]+a*Y[s.J]-a*b-W,B*X[s.I]+A_*Y[s.J]-A_*B-W,W-B*X[s.I]-a*Y[s.J]+a*B,W-b*X[s.I]-A_*Y[s.J]+A_*b]); sc=vi*(.02+abs(s.P.ravel())+s.S1.ravel()/s.B1.ravel())[None]; sc[vi<1e-6]=0; kk,pp=np.unravel_index(np.argsort(-sc.ravel())[:80],sc.shape); g=sc[kk,pp]>1e-7*0+1e-6; kk,pp=kk[g],pp[g]
            if CAPR:
                sl=s.cap-Y.sum(); 
                if sl>1e-6: wi=W.reshape(s.nS,s.nT).sum(1); v4=-((X-xl)*0+s.cap*X-wi-xl*(s.cap-Y.sum())); v5=-(xu*(s.cap-Y.sum())-s.cap*X+wi); e4=np.where((v4>1e-5)&(xl>0))[0]; e5=np.where(v5>1e-5)[0]; kk=np.r_[kk,np.full(len(e4),4),np.full(len(e5),5)]; pp=np.r_[pp,e4,e5]
            if not len(kk): break
            E_,rh=s.rows(xl,xu,yl,yu,kk,pp); m2=len(kk); H.addRows(m2,np.full(m2,-1e30),rh,E_.nnz,E_.indptr[:-1].astype(np.int32),E_.indices.astype(np.int32),E_.data); kind=np.r_[kind,kk]; p=np.r_[p,pp]
            if rnd>=2 and last-best<.02*(best-target): break
            last=best
        if x is not None and len(lam)==s.m0+len(kind): g=abs(lam[s.m0:])>1e-9; keep=(kind[g],p[g])
        elif x is not None: n_=len(lam)-s.m0; g=np.r_[abs(lam[s.m0:])>1e-9,np.zeros(len(kind)-n_,bool)]; keep=(kind[g],p[g])
        else: keep=(kind,p)
        return best,x,keep
    def ray(s,H,lo,hi,box,kind,p):
        try: r_=H.getDualRay()
        except Exception: return False
        v=np.array(r_[-1] if isinstance(r_,(tuple,list)) else r_,float)
        if v.size!=s.m0+len(kind) or not np.isfinite(v).all(): return False
        c=s.c; s.c=np.zeros(s.n)
        try: z=min(s.weak(g*v/max(abs(v).max(),1e-300),lo,hi,box,kind,p) for g in (1.,-1.))
        finally: s.c=c
        return z<-1e-7
    def weak(s,lam,lo,hi,box,kind,p):          # weak duality with the sign-corrected multipliers
        m=len(lam)-s.m0; kind,p=kind[:m],p[:m]; l0=np.where(s.eq,lam[:s.m0],np.maximum(lam[:s.m0],0)); l1=np.maximum(lam[s.m0:],0); E_,rh=s.rows(*box,kind,p); r=s.c-s.A0.T@l0-E_.T@l1; return float(l0@s.b0+l1@rh+np.where(r>0,r*hi,r*lo).sum())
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
            xl,xu,yl,yu=box
            if x is None: ky=(yu-yl).argmax(); kx=(xu-xl).argmax(); byy=(yu-yl)[ky]/s.cap>=(xu-xl)[kx]; vy=.5*(yl+yu)[ky]; vx=.5*(xl+xu)[kx]
            else:
                X,Y,W=x[:s.nS],x[s.oy:s.ow],x[s.ow:s.os].reshape(s.nS,s.nT); E=abs(W-X[:,None]*Y[None])*(.01+abs(s.P)+s.S1/s.B1); et=E.sum(0); ei=E.sum(1); ky=et.argmax(); kx=ei.argmax(); byy=et[ky]*(yu-yl)[ky]/max(yu[ky],1e-9)>=ei[kx]*(xu-xl)[kx]/max(xu[kx],1e-9); vy,vx=Y[ky],X[kx]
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
def certify(p,nd,d,tl=150.,eps=.0015,log=False):          # True if the node cannot hold a solution with at most N pools
    d,D0=safe(p,nd,d); P,S1,B1,Ts,Cl,_=prices(p,nd,d); m=len(nd.A); t0=time.time()
    if m>p.N: return True,{'why':'more than N designated pools'}
    EX=extra(p,nd)
    B=[PB(P,S1,B1,Ts,p.Tr,h,K,p.cap,ex) for (h,K),ex in zip(Cl,EX)]; [b.start() for b in B]; mult=np.array([1.]*m+[float(p.N-m)]); lev=np.zeros(m+1)
    val=np.array([max(-1.,sum(0. for _ in ()) ) for b in B])          # known values are not needed: work always goes to the class with the largest share
    while True:
        top=np.array([b.top for b in B]); 
        if (top[:m]<-1e8).any(): return True,{'why':'a designated pool cannot exist','class':int(top[:m].argmin()),'nodes':[b.nodes for b in B],'t':time.time()-t0,'bad':sum(b.bad for b in B)}
        lb=D0+(1-top[:m]).sum()+(p.N-m)*(1-max(top[m],0.)); 
        if lb>p.N+1e-4: return True,{'lb':lb,'nodes':[b.nodes for b in B],'t':time.time()-t0,'bad':sum(b.bad for b in B)}
        if time.time()-t0>tl: return False,{'lb':lb,'nodes':[b.nodes for b in B],'t':time.time()-t0,'top':top.tolist()}
        # next class: not started first, then the largest possible gain (distance to the best true value known in the class)
        c=None
        for j,b in enumerate(B):
            if b.nodes==0 and b.heap: c=j; break
        if c is None:
            g=np.array([(top[j]-B[j].best)*mult[j]/(20.+B[j].nodes) if B[j].heap else -1 for j in range(m+1)]); c=int(g.argmax())
            if g[c]<0: return False,{'lb':lb,'why':'all classes finished','nodes':[b.nodes for b in B],'top':top.tolist()}
        b=B[c]
        if not hasattr(b,'best'):          # best true value in this class, by the heuristic pricing (only steers the effort)
            h,K=Cl[c]; S2=np.where(K>0,BIG,0.); V,XX,YY=pricex(P,S1,B1,S2,np.where(K>0,K,1.),h,p.cap,600,1,np.eye(p.a.nS),40,Ts,p.Tr,EX[c]); V=V-S2.sum(); b.best=max(-5.,float(V.max()))
        b.work(b.best+eps,1 if b.nodes==0 else 60)
