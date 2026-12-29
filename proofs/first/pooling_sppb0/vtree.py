"""Independent check of the tree of an spp instance.     vtree.py OUTDIR STAGE WORKERS [SAMPLE]
Shares no code with sbb.py.  The relaxation is built here from the flows of the original file (chkmodel_spp.py compares it with all three files): path flows w(i,l,t), direct flows z, mixes q(i,l); all columns with their plain limits min(supply,demand,capacity).
A split is [pool, kind, index, al]: kind 1: share of terminal index in the deliveries of the pool, kind 0: share of source index in its mix; first child share<=al, second child share>=al.
 1. completeness: starting from one node without splits, every open node of a stage is replaced by the two halves of a split, a closed node or an open node; nothing is left out;
 2. every end node: the LP is solved, its multipliers are taken, and the weak-duality value  l.b + sum_j min(0,c_j-(A'l)_j) ub_j  minus a bound of its whole rounding error is the proved value of the node.
    The rows sum_i q(i,l)=1 may be broken at a price, so every LP has a solution (this only weakens the relaxation).
The proved bound is the smallest of these values.  Used from outside: ub_y_<b>.json, upper limits of some deliveries for points better than the cutoff and the total of the terminals that carry nothing then, ub_t_<b>.json (certified by chkrange_spp.py).
vrows_<b>.npy: the rows of the network that are used in the first pass (leaving out rows only weakens the relaxation).
Second pass: the end nodes whose value stays below the target of the tree are computed again with all rows of the network; the larger of the two values counts (each is a proved one).
SEED: random seed of the LP solver; every seed but 7 has its own file of values (check_<STAGE>_s<SEED>.jsonl)."""
import sys,os,json,time,pickle,multiprocessing as mp
import numpy as np, scipy.sparse as sp, highspy
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; U=2.**-53; PEN=1e5; inf=1e30
def model(b,rowuse=None):
    sys.path.insert(0,os.environ.get('NETDIR',os.path.dirname(os.path.abspath(__file__)))); from net import get
    N=get(b); d=json.load(open(HERE+'net_%s.json'%b))          # i,l,t of every path, i,t of every direct flow, capacities (written and compared with the files by chkmodel_spp.py)
    I,L,T=map(np.array,(d['i'],d['l'],d['t'])); zi,zt=np.array(d['zi']),np.array(d['zt']); su,tu,pc=(np.array(d[k],float) for k in ('su','tu','pc')); nw=len(I); QP=sorted({(int(l),int(i)) for l,i in zip(L,I)}); qi={k:j for j,k in enumerate(QP)}; nq=len(QP); nz=len(zi); n=nw+nz+nq
    ub=np.r_[np.minimum(np.minimum(su[I],tu[T]),pc[L]),np.minimum(su[zi],tu[zt]),np.ones(nq)]; c=np.r_[N.c,np.zeros(nq)]; UY={(l,t):min(pc[l],tu[t]) for l,t in zip(L.tolist(),T.tolist())}
    nolim=bool(os.environ.get('NOLIM'))          # only for chktrue.py: without the certified limits, which hold for points better than the cutoff only (a weaker relaxation)
    for l,t,u in ([] if nolim else json.load(open(HERE+'ub_y_%s.json'%b))): UY[l,t]=min(UY[l,t],u)
    for t,u in ([] if nolim else json.load(open(HERE+'ub_t_%s.json'%b))): ub[:nw][T==t]=np.minimum(ub[:nw][T==t],u); ub[nw:nw+nz][zt==t]=np.minimum(ub[nw:nw+nz][zt==t],u)          # certified: nothing goes there
    A0=sp.hstack([N.A,sp.csr_matrix((N.A.shape[0],nq))]).tocsr(); R=[A0]; rhs=[np.asarray(N.u,float)]
    E=sp.csr_matrix((np.ones(nw),([qi[int(l),int(i)] for l,i in zip(L,I)],np.arange(nw))),shape=(nq,n)).tolil()
    for (l,i),j in qi.items(): E[j,nw+nz+j]=-pc[l]
    R.append(E.tocsr()); rhs.append(np.zeros(nq)); ky=sorted(k for k in UY if UY[k]<min(pc[k[0]],tu[k[1]])); Yr=sp.lil_matrix((len(ky),n))
    for r,(l,t) in enumerate(ky): Yr[r,np.where((L==l)&(T==t))[0]]=1.
    if ky: R.append(Yr.tocsr()); rhs.append(np.array([UY[k] for k in ky]))
    A=sp.vstack(R).tocsr(); rhs=np.concatenate(rhs)
    return dict(n=n,nw=nw,nz=nz,nq=nq,I=I,L=L,T=T,qi=qi,ub=ub,c=c,A=A,rhs=rhs,UY=UY,pc=pc,nL=len(pc),nlim=len(ky))
class Leaf:
    def __init__(s,m,rows=None):
        s.__dict__.update(m); s.A=s.A if rows is None else s.A[rows]; s.rhs=s.rhs if rows is None else s.rhs[rows]; S1=sp.csr_matrix((np.ones(s.nq),([l for l,i in s.qi],[s.nw+s.nz+j for j in s.qi.values()])),shape=(s.nL,s.n)); nL=s.nL          # sum q + e1 - e2 = 1 with prices PEN
        s.A=sp.vstack([sp.hstack([s.A,sp.csr_matrix((s.A.shape[0],2*nL))]),sp.hstack([S1,sp.identity(nL),-sp.identity(nL)])]).tocsr(); s.rhs=np.r_[s.rhs,np.ones(nL)]; s.c=np.r_[s.c,np.full(2*nL,PEN)]; s.ub=np.r_[s.ub,np.ones(nL),np.full(nL,25.)]; s.N_=s.n+2*nL; s.eq=np.zeros(len(s.rhs),bool); s.eq[-nL:]=True; s.m0=len(s.rhs); s.aA=abs(s.A)
        s.P=[np.where(s.L==l)[0] for l in range(nL)]; s.Tl=[sorted(set(s.T[p].tolist())) for p in s.P]; s.Il=[sorted(set(s.I[p].tolist())) for p in s.P]; H=s.H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('random_seed',int(os.environ.get('SEED','7'))); H.setOptionValue('simplex_dual_edge_weight_strategy',1); lp=highspy.HighsLp(); C=s.A.tocsc(); lp.num_col_=s.N_; lp.num_row_=s.m0; lp.col_cost_=s.c; lp.col_lower_=np.zeros(s.N_); lp.col_upper_=s.ub; lp.row_lower_=np.where(s.eq,s.rhs,-inf); lp.row_upper_=s.rhs; lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=C.indptr; lp.a_matrix_.index_=C.indices; lp.a_matrix_.value_=C.data; H.passModel(lp); H.run(); s.stack=[]; s.nr=s.m0; s.again=0; s.bst=[]; s.nsep=0; s.uw=np.array([min(s.UY[int(l),int(t)],s.pc[l]) for l,t in zip(s.L,s.T)]); s.jq=np.array([s.nw+s.nz+s.qi[int(l),int(i)] for l,i in zip(s.L,s.I)])
    def split(s,x,old):
        """rows of one split x=(pool,kind,index,al,side); side +1: share<=al.  Factor F = side*(share-al) <= 0"""
        l,k,e,al,sd=x; p=s.P[l]; g=lambda kk,ee,q: ((s.I[q]==ee) if kk==0 else (s.T[q]==ee)).astype(float); f=sd*(g(k,e,p)-al); R=[]
        if k==1:
            for i in s.Il[l]: m=s.I[p]==i; R.append((p[m],f[m],0.))                                   # F*q(i)*Y <= 0
        else:
            j=s.nw+s.nz+s.qi[l,e]; R.append((np.array([j]),np.array([float(sd)]),sd*al))                 # share itself
            for t in s.Tl[l]: m=s.T[p]==t; R.append((p[m],f[m],0.)); u=min(s.UY[l,t],s.pc[l]); R.append((np.r_[p[m],j],np.r_[-f[m],sd*u],sd*al*u))          # F*y(t)<=0,  F*(u-y(t))<=0
            R.append((np.r_[p,j],np.r_[-f,sd*s.pc[l]],sd*al*s.pc[l]))                                       # F*(capacity-Y)<=0
        for l2,k2,e2,a2,s2 in old:
            if l2==l and k2!=k: R.append((p,-f*(s2*(g(k2,e2,p)-a2)),0.))                                # product of two factors <=0 is >=0
        return R
    def goto(s,cuts):
        """rows of the present node: common start with the last node is kept"""
        k=0
        while k<min(len(cuts),len(s.stack)) and s.stack[k][0]==cuts[k]: k+=1
        s.stack=s.stack[:k]; nr=s.stack[-1][2] if k else s.m0
        if s.nr>nr: s.H.deleteRows(s.nr-nr,np.arange(nr,s.nr,dtype=np.int32)); s.nr=nr
        for x in cuts[k:]:
            R=s.split(x,[y[0] for y in s.stack]); R=[(i[abs(v)>0],v[abs(v)>0],r) for i,v,r in R]; R=[q for q in R if len(q[0])]; st=np.cumsum([0]+[len(q[0]) for q in R]); s.H.addRows(len(R),np.full(len(R),-inf),np.array([q[2] for q in R],float),int(st[-1]),st[:-1].astype(np.int32),np.concatenate([q[0] for q in R]).astype(np.int32),np.concatenate([q[1] for q in R])); s.nr+=len(R); s.stack.append((x,R,s.nr))
    def start(s,cuts,nx,stop):
        """only for speed: the solver forgets its basis when rows are taken out, so the basis is stored at the split where the way to the next end node (nx splits in common) leaves the present one, and every LP starts from the last stored basis on its way"""
        S=s.bst
        while S and (S[-1][0]>len(cuts) or S[-1][1]!=cuts[:S[-1][0]]): S.pop()
        def warm():
            if S: B=S[-1][2]; X=highspy.HighsBasis(); X.col_status=B.col_status; r=list(B.row_status); X.row_status=r+[highspy.HighsBasisStatus.kBasic]*(s.nr-len(r)); X.valid=True; s.H.setBasis(X)
        if (S[-1][0] if S else 0)<nx<len(cuts): s.goto(cuts[:nx]); warm(); s.H.setOptionValue('objective_bound',stop); s.H.run(); S.append((nx,cuts[:nx],s.H.getBasis()))
        s.goto(cuts); warm()
    def bound(s,extra,stop=inf):
        """weak-duality value of the LP as it stands, minus its rounding-error bound.  stop: the simplex method may end when its dual value has passed this number; whatever multipliers it leaves, the value computed here from them is a proved one"""
        H=s.H; H.setOptionValue('objective_bound',stop); H.run(); ms=H.getModelStatus(); MS=highspy.HighsModelStatus
        if ms==MS.kObjectiveBound:
            v,er=s.weak(extra)
            if v>=stop-.01: return v,er
            s.again+=1; H.setOptionValue('objective_bound',inf); H.run(); ms=H.getModelStatus()
        if ms!=MS.kOptimal: H.clearSolver(); H.setOptionValue('objective_bound',inf); H.run()
        return s.weak(extra)
    def weak(s,extra):
        H=s.H
        y=np.array(H.getSolution().row_dual); a=y[:s.m0]; a=np.where(s.eq,a,np.minimum(a,0.)); r=s.c-s.A.T@a; mag=abs(s.c)+s.aA.T@abs(a); v=float(a@s.rhs); mv=float(abs(a)@abs(s.rhs)); k=s.m0
        for R in [q[1] for q in s.stack]+[extra]:
            for i,w,rh in R:
                d=y[k]; k+=1
                if d<0: r[i]-=d*w; mag[i]+=abs(d*w); v+=d*rh; mv+=abs(d*rh)
        assert k==len(y); t=np.where(r<0,r*s.ub,0.); v+=float(t.sum()); er=4*(s.N_+k+50)*U*1.01*(mv+float((mag*s.ub).sum())); return v-er,er
    def value(s,cuts,goal=None,rounds=15,nx=0):
        """proved value of a node.  If it is below the goal, violated rows w(i,l,t) <= u(l,t) q(i,l) are added (valid everywhere: w=q*y and y<=u), found here from the LP solution, and taken out again at the end"""
        extra=[]; stop=inf if goal is None else goal+.02; s.start(cuts,nx,stop); v,er=s.bound(extra,stop)
        for _ in range(rounds):
            if goal is None or v>=goal: break
            x=np.array(s.H.getSolution().col_value); d=x[:s.nw]-s.uw*x[s.jq]; k=np.where(d>1e-4)[0]; k=k[np.argsort(-d[k])][:60]
            if len(k)==0: break
            R=[(np.array([p,s.jq[p]]),np.array([1.,-s.uw[p]]),0.) for p in k]; s.H.addRows(len(R),np.full(len(R),-inf),np.zeros(len(R)),2*len(R),np.arange(0,2*len(R),2,dtype=np.int32),np.concatenate([q[0] for q in R]).astype(np.int32),np.concatenate([q[1] for q in R])); extra+=R; v2,e2=s.bound(extra,stop)
            if v2>v: v,er=v2,e2
        if extra: s.H.deleteRows(len(extra),np.arange(s.nr,s.nr+len(extra),dtype=np.int32)); s.nsep+=1
        return v,er
def read(out,stage):
    """replays the tree; returns the end nodes [splits, closed or open]"""
    front=[[]]; closed=[]; count=0
    for k in range(1,stage+1):
        items={i:c for i,c in enumerate(front)}; nxt=len(items); new=[]; T_=None
        for line in open(out+'/tree_%d.jsonl'%k):
            i,o=json.loads(line); c=items.pop(i); st=[c]; pend=[]
            for q in o:
                assert st; c=st.pop(); count+=1
                if q==0: closed.append(c)
                elif len(q)==2: pend.append((q,c))
                else:
                    l,kd,e,al=q; assert 0<al<1; st.append(c+[(l,kd,e,al,-1)]); st.append(c+[(l,kd,e,al,1)])
            assert not st; new.append((i,pend))
            # an open node below the target of the stage was worked on again under the next free number
            for q,c in pend:
                if q[0]==1 and q[1]<TARGET[k]: items[nxt]=c; nxt+=1
                else: FR.setdefault(k,[]).append(c)
        assert not items,'stage %d is not finished'%k; front=FR.get(k,[])
    return front,closed,count
FR={}; TARGET={}
def init(b): global LF,LA,INST_; LA=None; INST_=b; r=np.load(HERE+'vrows_%s.npy'%b) if os.path.exists(HERE+'vrows_%s.npy'%b) else None; LF=Leaf(model(b),r)
def common(a,b):
    k=0
    while k<min(len(a),len(b)) and a[k]==b[k]: k+=1
    return k
def job2(a):
    """second pass: one end node with all rows"""
    global LA
    if LA is None: LA=Leaf(model(INST_))
    k,c,g=a; v,e=LA.value(c,g); return k,v,e
def job(a): k,L=a; R=[LF.value(c,g,nx=common(c,L[j+1][0]) if j+1<len(L) else 0) for j,(c,g) in enumerate(L)]; return k,[r[0] for r in R],max(r[1] for r in R)
if __name__=='__main__':
    out,stage,nw=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); smp=int(sys.argv[4]) if len(sys.argv)>4 else 0; b=os.environ.get('INST','a5')
    for k,x in enumerate(json.load(open(out+'/targets.json'))): TARGET[k+1]=x
    t0=time.time(); front,closed,cnt=read(out,stage); print('tree complete: nodes',cnt,'closed',len(closed),'open',len(front),'%.0fs'%(time.time()-t0),flush=True); L=closed+front; ty=np.r_[np.zeros(len(closed),int),np.ones(len(front),int)]
    if smp: j=np.random.default_rng(1).choice(len(L),min(smp,len(L)),replace=False); j.sort(); L=[L[x] for x in j]; ty=ty[j]
    o=sorted(range(len(L)),key=lambda k:L[k]); L=[(L[k],TARGET[stage if ty[k] else max(TARGET)]) for k in o]; ty=ty[o]          # neighbours in the tree follow each other, so most rows stay in the LP
    V=np.full(len(L),np.nan); er=0.; t0=last=time.time(); sd=os.environ.get('SEED','7'); tag=('_s'+sd if sd!='7' else '')+('_sample' if smp else ''); f=out+'/check_%d%s.jsonl'%(stage,tag); B_=200
    if os.path.exists(f) and not smp:          # goes on after an interruption: finished blocks of the same tree
        for q in open(f):
            try: k,v,e,h=json.loads(q)
            except ValueError: continue
            if h==len(L): V[k:k+len(v)]=np.fmax(V[k:k+len(v)],v); er=max(er,e)
    J=[(k,L[k:k+B_]) for k in range(0,len(L),B_) if not np.isfinite(V[k:k+B_]).all()]; g=open(f,'a'); g.write('\n')
    with mp.Pool(nw,initializer=init,initargs=(b,)) as po:
        for k,v,e in po.imap_unordered(job,J):
            V[k:k+len(v)]=v; er=max(er,e); g.write(json.dumps([k,v,e,len(L)])+'\n'); g.flush()
            if time.time()-last>60: last=time.time(); print('  %.0fs'%(time.time()-t0),int(np.isfinite(V).sum()),'of',len(L),'smallest closed %.4f open %.4f'%(np.nanmin(np.r_[V[ty==0],9e9]),np.nanmin(np.r_[V[ty==1],9e9])),flush=True)
        assert np.isfinite(V).all(); low=[k for k in range(len(L)) if V[k]<L[k][1]]; print('first pass ended: %d of %d nodes below their target, smallest %.4f; now with all rows'%(len(low),len(L),V.min()),flush=True); d=0
        for k,v,e in po.imap(job2,[(k,)+L[k] for k in low],chunksize=20):
            V[k]=max(V[k],v); er=max(er,e); d+=1; g.write(json.dumps([k,[v],e,len(L)])+'\n')
            if time.time()-last>60: last=time.time(); g.flush(); print('  %.0fs'%(time.time()-t0),d,'of',len(low),'with all rows; still below:',sum(V[j]<L[j][1] for j in low[:d]),flush=True)
        if low: print('second pass ended: still below their target',sum(V[j]<L[j][1] for j in low),'smallest %.4f'%min(V[j] for j in low),flush=True)
    g.close(); np.save(out+'/values_%d%s.npy'%(stage,tag),V); print('PROVED VALUES: closed nodes >= %.4f, open nodes >= %.4f'%(np.min(np.r_[V[ty==0],9e9]),np.min(np.r_[V[ty==1],9e9])),'largest rounding-error bound %.1e'%er,'nodes checked',len(L),'of',len(closed)+len(front),'%.0fs'%(time.time()-t0))
