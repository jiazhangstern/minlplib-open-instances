"""Branch and bound for: no solution with loss<=EPS uses at most N pools (pools relaxed to identical ones of capacity CAP with all arcs).
A node has designated pools: pool j carries at least lo_p/2 of every pair p in A_j and more of p than any other pool (so every other pool carries at most hi_p/2).  Branching on a pair p: it goes to one of the designated pools, to a new one, or no pool carries lo_p/2 (then at least two pools are needed for p).
Node bound: Dantzig-Wolfe master (one class of columns per designated pool with weight 1, one class for the others), cover cuts, blending LP with loss<=EPS.  PRICING IS HEURISTIC here: a pruned node is numeric evidence, not a proof; the certificate step is separate."""
import os,sys,time,pickle,heapq
from cov import *
from gpf import patterns
@nb.njit(cache=True)
def fill2(P,S1,B1,S2,B2,w,h,cap,z,Ts,Tr):
    A,T=P.shape; n=0; W=w.sum(); sl=np.empty(T*(2*A+2)); ln=np.empty(T*(2*A+2)); ix=np.empty(T*(2*A+2),np.int64); bp=np.empty(2*A+1); bs=np.empty(2*A+1)
    for b in range(T):
        u=cap; s=0.; m=0
        for a in range(A):
            if w[a]>1e-12:
                s+=P[a,b]*w[a]
                if h[a,b]/w[a]<u: u=h[a,b]/w[a]
                if S1[a,b]>0: q=S1[a,b]*w[a]/B1[a,b]; s+=q; bp[m]=B1[a,b]/w[a]; bs[m]=q; m+=1
                if S2[a,b]>0: q=S2[a,b]*w[a]/B2[a,b]; s+=q; bp[m]=B2[a,b]/w[a]; bs[m]=q; m+=1
        if Ts[b]>0 and W>1e-9: q=Ts[b]*W/Tr[b]; s+=q; bp[m]=Tr[b]/W; bs[m]=q; m+=1
        if s<=0: continue
        o=np.argsort(bp[:m]); lo=0.
        for q_ in range(m+1):
            e=min(bp[o[q_]],u) if q_<m else u
            if e>lo:
                if s<=0: break
                sl[n]=s; ln[n]=e-lo; ix[n]=b; n+=1; lo=e
            if q_<m: s-=bs[o[q_]]
    o=np.argsort(-sl[:n]); r=cap; z[:]=0; v=0.
    for q_ in o:
        a=min(ln[q_],r); z[ix[q_]]+=a; v+=a*sl[q_]; r-=a
        if r<=1e-12: break
    return v
@nb.njit(cache=True)
def alt2(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr):
    S,T=P.shape; y=np.zeros(T); Q=P.T.copy(); z0=np.zeros(S); z1=np.ones(S); best=-1.; bx=x.copy(); by=y.copy(); hT=h.T.copy(); s1=S1.T.copy(); b1=B1.T.copy(); s2=S2.T.copy(); b2=B2.T.copy()
    for k in range(it):
        v=fill2(P,S1,B1,S2,B2,x,h,cap,y,Ts,Tr)
        if v<=best+1e-10: break
        best=v; bx[:]=x; by[:]=y; X=x.sum()
        for t in range(T):
            g=Ts[t]/Tr[t] if (Ts[t]>0 and y[t]*X<Tr[t]) else 0.
            for i in range(S): Q[t,i]=P[i,t]+g
        fill2(Q,s1,b1,s2,b2,y,hT,1.,x,z0,z1)
        if x.sum()<=0: break
    return best,bx,by
@nb.njit(cache=True)
def price2(P,S1,B1,S2,B2,h,cap,ns,seed,X0,it,Ts,Tr):
    np.random.seed(seed); S,T=P.shape; n0=X0.shape[0]; V=np.full(n0+ns,-1.); XX=np.zeros((n0+ns,S)); YY=np.zeros((n0+ns,T)); R2=np.zeros(T); nd=0
    for t in range(T):
        for s in range(S):
            if S2[s,t]>0: R2[nd]=t; nd+=1; break
    for k in range(n0+ns):
        if k<n0: x=X0[k].copy()
        else:
            x=np.zeros(S); u=np.random.random(); t=int(R2[np.random.randint(0,nd)]) if nd>0 and u<.8 else np.random.randint(0,T)
            if u<.45 and n0>0:
                x=X0[np.random.randint(0,n0)].copy()
                for s in range(S): x[s]*=np.exp(.7*np.random.normal())
                if np.random.random()<.5: x[np.random.randint(0,S)]+=.2*np.random.random()
            elif u<.85:
                for s in range(S):
                    if S2[s,t]>0 or (np.random.random()<.6 and (P[s,t]>-.05 or S1[s,t]>0)): x[s]=h[s,t]*np.random.random()
            else:
                for j in range(np.random.randint(1,5)): x[np.random.randint(0,S)]=np.random.random()
            if x.sum()<=0: x[np.random.randint(0,S)]=1.
            x/=x.sum()
        v,a,b=alt2(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr); V[k]=v; XX[k]=a; YY[k]=b
    return V,XX,YY
@nb.njit(cache=True)
def fill3(P,S1,B1,S2,B2,w,h,cap,z,Ts,Tr,zl,zu,full):          # as fill2, with limits zl<=z<=zu; full: the sum must reach cap
    A,T=P.shape; n=0; W=w.sum(); sl=np.empty(T*(2*A+3)); ln=np.empty(T*(2*A+3)); ix=np.empty(T*(2*A+3),np.int64); bp=np.empty(2*A+1); bs=np.empty(2*A+1); r=cap; v=0.
    for b in range(T):
        u=min(cap,zu[b]); s=0.; m=0
        for a in range(A):
            if w[a]>1e-12:
                s+=P[a,b]*w[a]
                if h[a,b]/w[a]<u: u=h[a,b]/w[a]
                if S1[a,b]>0: q=S1[a,b]*w[a]/B1[a,b]; s+=q; bp[m]=B1[a,b]/w[a]; bs[m]=q; m+=1
                if S2[a,b]>0: q=S2[a,b]*w[a]/B2[a,b]; s+=q; bp[m]=B2[a,b]/w[a]; bs[m]=q; m+=1
        if Ts[b]>0 and W>1e-9: q=Ts[b]*W/Tr[b]; s+=q; bp[m]=Tr[b]/W; bs[m]=q; m+=1
        l0=zl[b]; u=max(u,l0); o=np.argsort(bp[:m]); lo=0.
        for q_ in range(m+1):
            e=min(bp[o[q_]],u) if q_<m else u
            if e>lo:
                if min(e,l0)>lo: v+=(min(e,l0)-lo)*s
                c=max(lo,l0)
                if e>c and (s>0 or full): sl[n]=s; ln[n]=e-c; ix[n]=b; n+=1
                lo=e
            if q_<m: s-=bs[o[q_]]
        z[b]=l0; r-=l0
    o=np.argsort(-sl[:n])
    for q_ in o:
        if r<=1e-12: break
        a=min(ln[q_],r); z[ix[q_]]+=a; v+=a*sl[q_]; r-=a
    return v
@nb.njit(cache=True)
def alt3(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr,xl,xu,yl,yu):          # as alt2 for a pool with limits on shares (x, sum 1) and deliveries (y)
    S,T=P.shape; y=np.zeros(T); Q=P.T.copy(); z0=np.zeros(S); z1=np.ones(S); best=-1e30; hT=h.T.copy(); s1=S1.T.copy(); b1=B1.T.copy(); s2=S2.T.copy(); b2=B2.T.copy()
    for i in range(S): x[i]=min(max(x[i],xl[i]),xu[i])
    d=1-x.sum()
    if d>0:
        g=(xu-x).sum()
        if g>0: x+=min(1.,d/g)*(xu-x)
    elif d<0:
        g=(x-xl).sum()
        if g>0: x-=min(1.,-d/g)*(x-xl)
    bx=x.copy(); by=y.copy()
    for k in range(it):
        v=fill3(P,S1,B1,S2,B2,x,h,cap,y,Ts,Tr,yl,yu,False)
        if v<=best+1e-10: break
        best=v; bx[:]=x; by[:]=y; X=x.sum()
        for t in range(T):
            g=Ts[t]/Tr[t] if (Ts[t]>0 and y[t]*X<Tr[t]) else 0.
            for i in range(S): Q[t,i]=P[i,t]+g
        fill3(Q,s1,b1,s2,b2,y,hT,1.,x,z0,z1,xl,xu,True)
        if x.sum()<=0: break
    return best,bx,by
@nb.njit(cache=True)
def price3(P,S1,B1,S2,B2,h,cap,ns,seed,X0,it,Ts,Tr,xl,xu,yl,yu):
    np.random.seed(seed); S,T=P.shape; n0=X0.shape[0]; V=np.full(n0+ns,-1e30); XX=np.zeros((n0+ns,S)); YY=np.zeros((n0+ns,T))
    for k in range(n0+ns):
        if k<n0: x=X0[k].copy()
        else:
            u=np.random.random(); x=X0[np.random.randint(0,n0)].copy()
            for s in range(S): x[s]*=np.exp(.7*np.random.normal())
            if u<.5: x[np.random.randint(0,S)]+=.3*np.random.random()
            elif u<.7:
                for j in range(np.random.randint(1,5)): x[np.random.randint(0,S)]+=np.random.random()
            x/=x.sum()
        v,a,b=alt3(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr,xl,xu,yl,yu); V[k]=v; XX[k]=a; YY[k]=b
    return V,XX,YY
def pricex(P,S1,B1,S2,B2,h,cap,ns,seed,X0,it,Ts,Tr,ex): return price2(P,S1,B1,S2,B2,h,cap,ns,seed,X0,it,Ts,Tr) if ex is None else price3(P,S1,B1,S2,B2,h,cap,ns,seed,X0,it,Ts,Tr,*ex)
def altx(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr,ex): return alt2(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr) if ex is None else alt3(P,S1,B1,S2,B2,h,cap,x,it,Ts,Tr,*ex)
def okw(h,K,ex,w):          # limits of a class, for the flows w of one pool
    if not ((w<=h*(1+1e-7)+1e-9).all() and (w>=K*(1-1e-7)).all()): return False
    if ex is None: return True
    f=w.sum(0); s=w.sum(1)/max(f.sum(),1e-30); xl,xu,yl,yu=ex; return bool((f<=yu*(1+1e-7)+1e-9).all() and (f>=yl*(1-1e-7)).all() and (s<=xu*(1+1e-7)+1e-9).all() and (s>=xl*(1-1e-7)).all())
def extra(p,nd):          # limits (xl,xu,yl,yu) on the shares (sum 1) and deliveries of the named pools; None if there are none
    E=[None]*(len(nd.A)+1)
    for j,i,t,b,v in nd.fl:
        if i>=0 and t>=0: continue
        if E[j] is None: E[j]=(np.zeros(p.a.nS),np.ones(p.a.nS),np.zeros(p.a.nT),np.full(p.a.nT,float(p.cap)))
        xl,xu,yl,yu=E[j]
        if i<0: (yl if b else yu)[t]=max(yl[t],v) if b else min(yu[t],v)
        else: (xl if b else xu)[i]=max(xl[i],v) if b else min(xu[i],v)
    return E
BIG=20.; OPT=[('simplex_strategy',4),('presolve','off')]; GAP=.03; STAT=[0.,0,0]; TOL=.003; PENB=2.
# BUDGET (environment): loss budget used in the certificates; the ranges come from EPS>=BUDGET, so they stay valid
class Prob:
    def __init__(s,eps,N=17,cap=CAP):
        g=s.g=Agg(); a=s.a=g.a; R=s.R=ranges(eps); s.eps=float(os.environ.get('BUDGET',eps)); assert s.eps<=eps; s.N=N; s.cap=cap; s.kf=-np.ones((a.nS,a.nT),int); s.hi=np.zeros((a.nS,a.nT)); s.lo=np.zeros((a.nS,a.nT))
        for k in range(g.nf): i,t=g.P[k]; s.kf[i,t]=k; s.hi[i,t]=R[k][1]+1e-6 if R[k][1]>1e-9 else 0.; s.lo[i,t]=max(R[k][0]-1e-6,0.)
        s.uz=np.array([R[k][1]+1e-6 if R[k][1]>1e-9 else 0. for k in range(g.nf,g.n)]); s.zero=[k for k in range(g.n) if R[k][1]<=1e-9]          # flows that are zero in every relaxed solution (guaranteed limits: chkin.py)
        s.need=[(int(i),int(t)) for i,t in zip(*np.where(s.lo>.05))]; s.Tl=tmin(g,eps); nM=g.M.shape[0]; s.nM=nM; 
        from scipy.optimize import linprog
        r=linprog(g.c,A_ub=g.M,b_ub=g.u,bounds=(0,None),method='highs-ds'); s.pi=np.maximum(-r.ineqlin.marginals,0); s.d=np.maximum(g.c+g.M.T@s.pi,0); s.d[s.d<1e-9]=0; s.jp=np.where(s.pi>1e-9)[0]; assert abs(-s.pi@g.u-LB)<1e-5; s.np_=len(s.jp)
        fk='keep_%g.npy'%eps          # rows of the blending LP that can be tight at this loss (the others follow from these); priced rows always stay
        if not os.path.exists(fk):
            H=g.lp(eps); M_=g.M.tocsr(); kp=[]
            for r_ in range(nM):
                H.changeColsCost(g.n,np.arange(g.n,dtype=np.int32),-M_[r_].toarray().ravel()); H.run()
                if -H.getInfo().objective_function_value>g.u[r_]-1e-6 or s.pi[r_]>1e-9: kp.append(r_)
            np.save(fk,kp)
        s.keep=np.array(sorted(set(np.load(fk).tolist())|set(s.jp.tolist()))); s.Mk=g.M.tocsr()[s.keep].tocsc(); s.uk=g.u[s.keep]; pos={r_:q_ for q_,r_ in enumerate(s.keep)}; s.pk=s.pi[s.jp]; s.jp=np.array([pos[r_] for r_ in s.jp]); s.nM=len(s.keep)
        s.F=np.vstack([s.Mk[:,:g.nf].toarray(),s.d[None,:g.nf]])
        s.Ts0=np.zeros(a.nT); s.Tr=np.ones(a.nT); s.Tk=np.zeros(a.nT,int)
        for t,b in s.Tl.items(): k=int(np.ceil(b/cap-1e-9))-1; s.Tr[t]=b-k*cap; s.Tk[t]=k+1
class Node:         # A: list of frozensets of pairs (designated pools); split: pairs carried by no pool to lo/2
    def __init__(s,A,split,fl=()): s.A=[frozenset(q) for q in A]; s.split=frozenset(split); s.fl=tuple((int(j),int(i),int(t),int(b),float(v)) for j,i,t,b,v in fl)          # fl: limits on designated pools, (pool, source, terminal, 0: <= / 1: >=, value): one flow; source -1: whole delivery to the terminal; terminal -1: share of the source in the pool
    def key(s): return (frozenset(s.A),s.split,s.fl)
def caps(p,nd):     # caps and needs per class: list of (h,K) with K the required amounts; last class = the others
    des={q for A in nd.A for q in A}; h=p.hi.copy(); B1=np.where(p.lo>.05,p.lo,1.); rhs=np.ones_like(h)
    for q in des: h[q]=p.hi[q]/2
    for q in nd.split: h[q]=min(h[q],p.lo[q]/2); B1[q]=p.lo[q]/2; rhs[q]=2.
    C=[]
    for A in nd.A:
        hh=h.copy(); K=np.zeros_like(h)
        for q in A: hh[q]=p.hi[q]; K[q]=p.lo[q]/2
        C.append((hh,K))
    C.append((h,np.zeros_like(h)))
    for j,i,t,b,v in nd.fl:
        if i<0 or t<0:          # consequences for single flows: w_it <= delivery to t, w_it <= share of i times capacity
            if b==0 and i<0: C[j][0][:,t]=np.minimum(C[j][0][:,t],v)
            if b==0 and t<0: C[j][0][i,:]=np.minimum(C[j][0][i,:],v*p.cap)
            continue
        if b==0: C[j][0][i,t]=min(C[j][0][i,t],v)
        else:
            C[j][1][i,t]=max(C[j][1][i,t],v)
            for c in range(len(C)):
                if c!=j: C[c][0][i,t]=min(C[c][0][i,t],max(p.hi[i,t]-v,0.))          # what is left for all other pools together
    return C,B1,rhs
def bigof(P,S1,h,K,cap,lev): return max(BIG,10*float(np.max(np.maximum(P,0.)*np.minimum(h,cap)+S1)),10*abs(lev)) if (K>0).any() else BIG          # penalty for missing a lower limit: larger than anything that can be gained by it
PERT=(.02,.1)
def solve(p,nd,start,tl=60.,seed=0,ns=250,stop=None,log=False,pert=None):
    """rows: blending rows (priced ones with an explicit slack), loss budget (reduced costs, penalised excess), cuts per needed pair, cuts per terminal, one weight row per class.  Pool columns enter the blending rows directly."""
    rc_,re=pert if pert is not None else (0.,0.); g,a=p.g,p.a; C,B1,rhs=caps(p,nd); m=len(nd.A); nM=p.nM; T_=list(p.Tl); nz=g.n-g.nf; rc={q:nM+1+j for j,q in enumerate(p.need)}; rT={t:nM+1+len(p.need)+j for j,t in enumerate(T_)}; rD=nM+1+len(p.need)+len(T_); nrow=rD+m+1
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); [H.setOptionValue(*o) for o in OPT]; lp=highspy.HighsLp(); cut=nrow-nM-1; Sd=sp.csr_matrix((np.ones(p.np_),(p.jp,np.arange(p.np_))),shape=(nM,p.np_)); pen=[r for r in range(nM+1,rD+m)]
    M=sp.vstack([sp.hstack([p.Mk[:,g.nf:],Sd,sp.csr_matrix((nM,1+len(pen)))]),sp.hstack([sp.csr_matrix(p.d[g.nf:][None]),sp.csr_matrix(p.pk[None]),sp.csr_matrix(([-1.],([0],[0])),shape=(1,1+len(pen)))]),sp.hstack([sp.csr_matrix((cut,nz+p.np_+1)),sp.csr_matrix((np.ones(len(pen)),(np.array(pen)-nM-1,np.arange(len(pen)))),shape=(cut,len(pen)))])]).tocsc()
    n0=M.shape[1]; lp.num_col_=n0; lp.num_row_=nrow; lp.col_cost_=np.r_[np.zeros(nz+p.np_),PENB,np.full(len(pen),PEN)]; lp.col_lower_=np.zeros(n0); lp.col_upper_=np.r_[p.uz,np.full(p.np_+1+len(pen),1e30)]; lo=np.full(nrow,-1e30); hi=np.full(nrow,1e30); hi[:nM]=p.uk; lo[p.jp]=p.uk[p.jp]; hi[nM]=p.eps*(1+re)
    for q,r in rc.items(): lo[r]=rhs[q]*(1-rc_)
    for t,r in rT.items(): lo[r]=p.Tk[t]*(1-rc_)
    lo[rD:rD+m]=1.; hi[rD:rD+m]=1.; lp.row_lower_=lo; lp.row_upper_=hi; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); cols=[]; F=p.F
    EX=extra(p,nd)
    def ok(c,w): return okw(C[c][0],C[c][1],EX[c],w)
    def add(c,x,y):
        w=np.outer(x,y); i,t=np.where(w>1e-8); v=np.zeros(nrow); k=p.kf[i,t]; v[:nM+1]=F[:,k]@w[i,t]
        for i_,t_ in zip(i,t):
            if (i_,t_) in rc: v[rc[i_,t_]]=min(1.,w[i_,t_]/B1[i_,t_])
        f=w.sum(0)
        for t_ in T_: v[rT[t_]]=min(1.,f[t_]/p.Tr[t_])
        v[rD+c]=1.; r=np.where(abs(v)>1e-9)[0]; H.addCol(1.,0.,1e30,len(r),r.astype(np.int32),v[r]); cols.append((c,x,y))
    for x,y in start:
        w=np.outer(x,y)
        for c in range(m+1):
            if ok(c,w): add(c,x,y)
    GPX=[patterns(C[c][0],C[c][1],p.cap)[0] for c in range(m)]
    for c in range(m):
        for x,y in GPX[c]: ok(c,np.outer(x,y)) and add(c,x,y)
    full=False; deep=False; t0=time.time(); it=0; have=[any(c==j for c,_,_ in cols) for j in range(m)]; OPTI=highspy.HighsModelStatus.kOptimal
    while True:
        it+=1; tt=time.perf_counter(); H.setOptionValue('simplex_iteration_limit',4000); H.run(); slow=False
        if H.getModelStatus()!=OPTI:
            slow=True
            for o in ([('simplex_strategy',1),('presolve','on')],[('simplex_strategy',4),('presolve','on')],[('solver','ipm'),('presolve','on')]):
                H.clearSolver(); [H.setOptionValue(*u) for u in o]; H.setOptionValue('simplex_iteration_limit',20000); H.run(); ok_=H.getModelStatus()==OPTI; H.setOptionValue('solver','choose'); [H.setOptionValue(*u) for u in OPT]
                if ok_: break
        STAT[0]+=time.perf_counter()-tt; STAT[1]+=1; STAT[2]+=slow
        if H.getModelStatus()!=OPTI: return 99.,[],{'why':'master '+H.modelStatusToString(H.getModelStatus()),'full':False}
        v=H.getInfo().objective_function_value; S_=H.getSolution(); d=np.array(S_.row_dual); xx=np.array(S_.col_value); P=np.full_like(p.hi,-1e3); o_=p.kf>=0; P[o_]=(d[:nM+1]@F)[p.kf[o_]]; S1=np.zeros_like(P)
        for q,r in rc.items(): S1[q]=max(d[r],0.)
        Ts=np.zeros(a.nT)
        for t,r in rT.items(): Ts[t]=max(d[r],0.)
        n=0; act=[(xx[n0+j],*cols[j]) for j in range(len(cols)) if xx[n0+j]>1e-7]; gap=0.; pn=xx[nz+p.np_:n0].sum()
        for c in range(m+1):
            h,K=C[c]; sg=1.-(d[rD+c] if c<m else 0.); S2=np.where(K>0,bigof(P,S1,h,K,p.cap,sg),0.); X=np.vstack([np.eye(a.nS)]*(c==m and full)+[x[None] for w,c_,x,y in act if c_==c]+([x[None] for x,y in GPX[c]] if c<m else [])+[np.full((1,a.nS),1./a.nS)]); V,XX,YY=pricex(P,S1,B1,S2,np.where(K>0,K,1.),h,p.cap,(ns if full else 25) if c<m and have[c] else (3*ns if full else 60),seed*1000+it,X,25,Ts,p.Tr,EX[c]); V=V-S2.sum(); o=np.argsort(-V); use=[]; top=0.
            for k in o[:120]:
                if V[k]<sg+TOL or len(use)>=(15 if c==m else 6): break
                w=np.outer(XX[k],YY[k])
                if not ok(c,w): continue
                top=max(top,V[k]-sg)
                if all(abs(w-u).sum()>1e-2*w.sum() for u in use): use.append(w); add(c,XX[k],YY[k]); n+=1
            if c<m and use: have[c]=True
            gap+=top*(1. if c<m else p.N-m)
        if log and (it%20==1 or n==0): print('   ',it,'pools %.4f'%v,'gap %.3f'%gap,'penalty %.3f'%pn,'new',n,'cols',len(cols),'%.1fs'%(time.time()-t0),flush=True)
        small=n==0 or gap<GAP
        if small and not full: full=True; continue
        if small and full and pert is not None and not deep: deep=True; ns=6*ns; continue
        if not small: full=False
        if small or time.time()-t0>tl or (stop is not None and v<stop and pn<1e-6): return v,act,{'it':it,'pen':pn,'t':time.time()-t0,'have':have,'full':small,'lag':v-gap,'dual':d}
def branchpair(p,nd,act):    # pair whose carriers are most mixed: weight of columns with at least lo/2 spread over classes and partners
    des={q for A in nd.A for q in A}|nd.split; best=(-1,None); m=len(nd.A)
    for q in p.need:
        if q in des: continue
        L=[(w,c,x[q[0]]*y[q[1]]) for w,c,x,y in act]; tot=np.zeros(m+1)
        for w,c,f in L: tot[c]+=w*min(1.,f/p.lo[q])
        s_=tot[:m]; spread=1-max(tot.max(),0)/max(tot.sum(),1e-9); sc=.3*min(p.lo[q]/30.,1.)+spread+ (0.5*min(1,sum(w for w,c,f in L if c==m and f<.5*p.lo[q] and f>.02*p.lo[q])))
        if sc>best[0]: best=(sc,q)
    return best[1]
def nofit(p,A,h):       # exact reason why no pool can carry all pairs of A: in one pool w(i,t)*w(i',t') = w(i,t')*w(i',t)
    A=list(A)
    for a in range(len(A)):
        for b in range(a):
            (i,t),(j,u)=A[a],A[b]
            if i!=j and t!=u and (p.lo[i,t]/2)*(p.lo[j,u]/2)>h[i,u]*h[j,t]*(1+1e-6): return True
    return False
def show(q): return 's%d>t%d'%q
if __name__=='__main__':
    eps=float(sys.argv[1]); TL=float(sys.argv[2]); p=Prob(eps); t0=time.time(); print('needed pairs',len(p.need),flush=True)
    C=COV(p.g,p.R,eps,p.Tl); v=C.solve(tl=60); pool0=[(x,y) for w,x,y in C.act]; root=Node([],[]); v,act,inf=solve(p,root,pool0,log=True); print('root %.4f'%v,'%.0fs'%(time.time()-t0),flush=True)
    order=[(23,16),(24,13),(20,9),(3,10),(21,1),(15,19),(7,20),(18,17),(13,3)]; A=[]; pool=pool0+[(x,y) for w,c,x,y in act]
    for q in order:
        A.append({q}); nd=Node(A,[]); v1,act1,i1=solve(p,nd,pool); v2,act2,i2=solve(p,Node(A[:-1],[q]),pool); print('designate',show(q),'%.4f'%v1,'all of it %s'%i1.get('full'),'| split instead %.4f'%v2,'%.0fs'%(time.time()-t0),'LP %.1fs %d runs %d stalled'%tuple(STAT),flush=True); pool+=[(x,y) for w,c,x,y in act1]
    pickle.dump((A,act1,v1),open('bbc_top.pkl','wb'))
