"""Spatial branch and bound for the spp pooling instances, splits on the share of one terminal in the deliveries of a pool (and, if wanted, on the share of one source in its mix).
Relaxation of a node: path flows w(i,l,t)>=0, deliveries y(l,t), direct flows z, all limits of the network; for every split  s(l,t)<=al or >=al  the rows  sum_t' (1[t'=t]-al) w(i,l,t') <=0 or >=0 for every source i of pool l
(valid because w(i,l,t)=q(i,l) y(l,t), so every source of a pool is spread over the terminals in the same way); for source shares the same with the roles exchanged; products of a source split and a terminal split are added too."""
import sys,os,pickle,time,heapq,contextlib,io
import numpy as np
HERE=os.environ.get('DATA',os.path.dirname(os.path.abspath(__file__)))+'/'
sys.path.insert(0,os.environ.get('NETDIR',os.path.dirname(os.path.abspath(__file__))))
import highspy, scipy.sparse as sp
inf=1e30; HS=highspy.HighsBasisStatus; BAS=HS.kBasic; ST=[HS.kLower,HS.kBasic,HS.kUpper,HS.kZero,HS.kNonbasic]; SI={x:k for k,x in enumerate(ST)}; MS=highspy.HighsModelStatus
def build(b,CUT):
    av=sys.argv; sys.argv=['x',b]; from gs import G; a=G(b); sys.argv=av; N=a.N; A=N.A.tocsc(); D=a.D; R=pickle.load(open(HERE+'rng_%s.pkl'%b,'rb')); assert R['cut']>=CUT-1e-9
    kw=np.where(np.array(R['RW'])>1e-7)[0]; kz=np.where(np.array(R['RZ'])[:,1]>1e-7)[0]; ys=np.unique(N.yi[kw]); ym={int(e):k for k,e in enumerate(ys)}; nw,ny,nz=len(kw),len(ys),len(kz); I=a.aq[N.qi[kw],0]; LL=a.aq[N.qi[kw],1]; YI=np.array([ym[int(e)] for e in N.yi[kw]]); yl=a.ay[ys,0]; yt=a.ay[ys,1]; m1=A.shape[0]
    Y=sp.csc_matrix((np.ones(nw),(YI,np.arange(nw))),shape=(ny,nw)); M=sp.vstack([sp.hstack([A[:,kw],sp.csc_matrix((m1,ny)),A[:,N.nw+kz]]),sp.hstack([Y,-sp.identity(ny),sp.csc_matrix((ny,nz))])]).tocsr(); keep=np.where(np.diff(M.indptr)>0)[0]; M=M[keep].tocsc(); M.sort_indices()
    return dict(nn=N.nw+a.nz,nw0=N.nw,QPall=sorted({(int(l),int(i)) for l,i in zip(a.aq[N.qi,1],a.aq[N.qi,0])}),nqq=len({(int(l),int(i)) for l,i in zip(a.aq[N.qi,1],a.aq[N.qi,0])}),b=b,CUT=CUT,M=M,rl=np.r_[np.full(m1,-inf),np.zeros(ny)][keep],ru=np.r_[N.u,np.zeros(ny)][keep],c=np.r_[N.c[kw],np.zeros(ny),N.c[N.nw+kz]],ub=np.r_[np.array(R['RW'])[kw]+1e-6,np.array(R['RY'])[ys,1]+1e-6,np.array(R['RZ'])[kz,1]+1e-6],nw=nw,ny=ny,nz=nz,I=I,LL=LL,YI=YI,T=yt[YI],yl=yl,yt=yt,nS=a.nS,nL=a.nL,nT=a.nT,kw=kw,kz=kz,ys=ys,cap=np.asarray(D['pc'],float),link=np.r_[np.ones(a.nS),np.zeros(a.nL),np.ones(m1-a.nS-a.nL),np.zeros(ny)][keep]>0)
def mixes(P,capL,full=True):
    """explicit mixes q(i,l): sum_i q=1, sum_t w(i,l,t)<=cap q(i,l), w(i,l,t)<=U(l,t) q(i,l)"""
    P=dict(P); nw,n=P['nw'],len(P['c']); QP=sorted({(int(l),int(i)) for l,i in zip(P['LL'],P['I'])}); ix={k:j for j,k in enumerate(QP)}; nq=len(QP); qe=np.array([ix[int(l),int(i)] for l,i in zip(P['LL'],P['I'])]); ql=np.array([l for l,i in QP]); Uy=P['ub'][nw:nw+P['ny']]
    E1=sp.csr_matrix((np.ones(nw),(qe,np.arange(nw))),shape=(nq,n)); r1=sp.hstack([E1,-sp.diags(capL[ql])]); r2=sp.hstack([sp.identity(nw),sp.csr_matrix((nw,n-nw)),sp.csr_matrix((-np.minimum(Uy[P['YI']],capL[P['LL']]),(np.arange(nw),qe)),shape=(nw,nq))]); r3=sp.hstack([sp.csr_matrix((P['nL'],n)),sp.csr_matrix((np.ones(nq),(ql,np.arange(nq))),shape=(P['nL'],nq))]); B=[sp.hstack([P['M'],sp.csr_matrix((P['M'].shape[0],nq))]),r1,r3]+([r2] if full else [])
    P['M']=sp.vstack(B).tocsc(); P['M'].sort_indices(); k=nw if full else 0; P['rl']=np.r_[P['rl'],np.full(nq,-inf),np.ones(P['nL']),np.full(k,-inf)]; P['ru']=np.r_[P['ru'],np.zeros(nq),np.ones(P['nL']),np.zeros(k)]; P['c']=np.r_[P['c'],np.zeros(nq)]; P['ub']=np.r_[P['ub'],np.ones(nq)]; P['qix']={(l,i):n+j for (l,i),j in ix.items()}; P['capL']=capL; P['Uy']=Uy; P['link']=np.r_[P['link'],np.zeros(P['M'].shape[0]-len(P['link']),bool)]; return P
def slim(P,level):
    """keeps the rows that carry a price in more than the share `level` of the sampled nodes (dropping rows only weakens the relaxation); deliveries y that lose their defining row go too"""
    d=np.load(HERE+'rowuse_%s.npz'%P['b']); P=dict(P); assert len(d['U'])==P['M'].shape[0]; k=np.where((d['U']>=level*d['n'])|(P['rl']==P['ru'])&(np.arange(len(d['U']))>=len(d['U'])-P['nL']))[0]; P['M']=P['M'].tocsr()[k].tocsc(); P['M'].sort_indices(); P['rl']=P['rl'][k]; P['ru']=P['ru'][k]; P['link']=P['link'][k]; P['rowid']=k; return P
def rd(x): return min(max(round(float(x),4),2e-4),1-2e-4)          # split values are stored with 4 digits, so they are rounded before the trial solves
def pk4(e): return e if isinstance(e,tuple) else int(e)
def finer(z,x,s):
    """the split z with the share itself, seven digits instead of four"""
    if z[2] not in (0,1): return None
    p=s.PP[z[1]]; w=np.maximum(x[p],0); m=(s.T[p]==z[3]) if z[2]==1 else (s.I[p]==z[3]); return z[:4]+(min(max(round(float(w[m].sum()/w.sum()),7),1e-6),1-1e-6),)+z[5:]
def addcuts(P,C,base=()):
    """C: cuts in the columns of the network (paths, direct flows, mixes (l,i) in sorted order) -> columns of P; base: numbers of the cuts that stay in the LP"""
    P=dict(P); nq=len(P['qix']); QP=sorted(P['qix']); N1=max(int(P['kw'].max()),0); n1=P['nn']; mp=np.full(n1+P['nqq'],-1); mp[P['kw']]=np.arange(P['nw']); mp[P['nw0']+P['kz']]=P['nw']+P['ny']+np.arange(P['nz'])
    for j,(l,i) in enumerate(P['QPall']):
        if (l,i) in P['qix']: mp[n1+j]=P['qix'][l,i]
    R=[]
    for k,v,d in C: m=mp[k]; o=m>=0; R.append((m[o],np.asarray(v)[o],float(d)))
    P['cpool']=R; B=[R[j] for j in base]
    if B: X=sp.csr_matrix((np.concatenate([c[1] for c in B]),np.concatenate([c[0] for c in B]),np.cumsum([0]+[len(c[0]) for c in B])),shape=(len(B),len(P['c']))); P['M']=sp.vstack([P['M'],X]).tocsc(); P['M'].sort_indices(); P['rl']=np.r_[P['rl'],np.full(len(B),-inf)]; P['ru']=np.r_[P['ru'],[c[2] for c in B]]; P['link']=np.r_[P['link'],np.zeros(len(B),bool)]
    return P
def isin(v,e): return np.asarray(e)[v] if isinstance(e,tuple) else (v==e).astype(float)          # e: one index, or a weight in [0,1] for every index
def pk(z): return z[5] if len(z)>5 else z[3]
class BB:
    qix=None
    def __init__(s,P,kinds='t',NC=16,ITL=60,LOOK=4,REL=4,DW=1):
        s.__dict__.update(P); s.kinds=kinds; s.NC,s.ITL,s.LOOK,s.REL,s.DW=NC,ITL,LOOK,REL,DW; s.n=len(s.c); s.m0=s.M.shape[0]; s.nlp=0; s.it=0
        H=s.H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('simplex_dual_edge_weight_strategy',s.DW); lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=s.m0; lp.col_cost_=s.c; lp.col_lower_=np.zeros(s.n); lp.col_upper_=s.ub; lp.row_lower_=s.rl; lp.row_upper_=s.ru; lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=s.M.indptr; lp.a_matrix_.index_=s.M.indices; lp.a_matrix_.value_=s.M.data; H.passModel(lp); H.setOptionValue('objective_bound',s.CUT); s.nr=s.m0
        s.PP=[np.where(s.LL==l)[0] for l in range(s.nL)]; s.PY=[np.where(s.yl==l)[0] for l in range(s.nL)]; s.PW=[np.where(s.YI==e)[0] for e in range(s.ny)]; s.PI=[[p[s.I[p]==i] for i in np.unique(s.I[p])] for p in s.PP]; s.pc={}          # pseudocosts (kind,l,idx,side) -> [sum of gain per unit, count]
        s.CB=highspy.HighsBasis
        if s.qix is not None: s.qj=[(np.array([j for (l2,i),j in s.qix.items() if l2==l]),np.array([i for (l2,i),j in s.qix.items() if l2==l])) for l in range(s.nL)]; s.Mw=s.M.tocsr()[np.where(s.link)[0]][:,:s.nw].T.tocsr(); s.lk=np.where(s.link)[0]; s.setpool(getattr(s,'cpool',[])); s.qk=np.array([s.qix[int(l),int(i)] for l,i in zip(s.LL,s.I)]); s.Uk=np.minimum(s.Uy[s.YI],s.capL[s.LL])
    def setpool(s,C):
        """C: cuts (columns, values, right side), valid everywhere"""
        s.cp=C; s.CM=sp.csr_matrix((np.concatenate([c[1] for c in C]),np.concatenate([c[0] for c in C]),np.cumsum([0]+[len(c[0]) for c in C])),shape=(len(C),s.n)) if C else sp.csr_matrix((0,s.n)); s.cr=np.array([c[2] for c in C],float)
    def separate(s,v,cu,x,viol=.05,most=30,rounds=4,least=.3):
        """adds violated rows w<=U q to the present node (rows of cu are in the LP) and solves again; returns value, items"""
        for _ in range(rounds):
            d=np.r_[x[:s.nw]-s.Uk*x[s.qk],s.CM@x-s.cr]; k=np.where(d>viol)[0]
            if len(k)==0: break
            k=k[np.argsort(-d[k])][:most]; new=[(int(s.LL[j]),2,int(j),0.,0) if j<s.nw else (-1,2,int(j),0.,0) for j in k]; s.add(new); cu=cu+new; v2=s.run()
            if v2>=s.CUT: return v2,cu,None
            x=np.array(s.H.getSolution().col_value); g=v2-v; v=max(v,v2)
            if g<least: break
        return v,cu,x
    def purge(s,cu,B):
        """drops the rows w<=Uq that carry no price; cu, basis -> cu, packed basis without them"""
        rs=list(B.row_status); keep=[]; out=rs[:s.m0]; p=s.m0
        for c,n in zip(cu,s.counts(cu)):
            if c[1]==2 and rs[p]==BAS: p+=n; continue
            keep.append(c); out+=rs[p:p+n]; p+=n
        assert p==len(rs)==s.nr,(p,len(rs),s.nr); X=s.CB(); X.col_status=B.col_status; X.row_status=out; X.valid=True; return keep,X
    def counts(s,cu):
        R=[]; a={}
        for l,kd,e,al,sg in cu:
            if kd==2: R.append(1); continue
            o=a.get((l,1-kd),0); a[l,kd]=a.get((l,kd),0)+1; R.append(o+(len(s.PI[l]) if kd==1 else 2*len(s.PY[l])+2))
        return R
    # a split: (l,kind,idx,al,sg): kind 1 share of terminal idx in pool l, kind 0 share of source idx in the mix; sg=+1: share<=al, -1: share>=al
    def rows(s,cuts,old=()):
        st=[0];idx=[];val=[];rh=[]; prev=list(old); s.cnt=[]
        def row(p,v,r=0.):
            k=abs(v)>1e-12; idx.append(p[k]); val.append(v[k]); st.append(st[-1]+int(k.sum())); rh.append(r)
        for cu in cuts:
            l,kd,e,al,sg=cu; p=s.PP[l]
            if kd==2:
                if e<s.nw: row(np.array([e,s.qk[e]]),np.array([1.,-s.Uk[e]]))
                else: row(*s.cp[e-s.nw])
                s.cnt.append(1); continue
            n0=len(rh)
            if kd==0:
                for y in s.PY[l]: q=s.PW[y]; row(q,sg*(isin(s.I[q],e)-al))
                if s.qix is not None:          # (share-al)*(U-y)>=0 and (share-al)*(cap-Y)>=0 with the sign of the split
                    j,js=s.qj[l]; f=isin(js,e) if isinstance(e,tuple) else None
                    if f is None: j=np.array([s.qix[l,e]]); f=np.ones(1)
                    for y in s.PY[l]: q=s.PW[y]; U=min(s.Uy[y],s.capL[l]); row(np.r_[q,j],np.r_[-sg*(isin(s.I[q],e)-al),sg*U*f],sg*al*U)
                    row(np.r_[p,j],np.r_[-sg*(isin(s.I[p],e)-al),sg*s.capL[l]*f],sg*al*s.capL[l]); row(j,sg*f,sg*al)
            else:
                for q in s.PI[l]: row(q,sg*(isin(s.T[q],e)-al))
            f=None
            for l2,k2,e2,a2,s2 in prev:
                if l2==l and k2!=kd and k2!=2:
                    if f is None: f=sg*(isin(s.I[p] if kd==0 else s.T[p],e)-al)
                    row(p,-f*(s2*(isin(s.I[p] if k2==0 else s.T[p],e2)-a2)))
            prev.append(cu); s.cnt.append(len(rh)-n0)
        return st,idx,val,rh
    def add(s,cuts,old=()):
        if not cuts: return
        st,idx,val,rh=s.rows(cuts,old); k=len(st)-1; s.H.addRows(k,np.full(k,-inf),np.array(rh,float),st[-1],np.array(st[:-1],np.int32),np.concatenate(idx).astype(np.int32),np.concatenate(val)); s.nr+=k
    def cutdown(s,k):
        if s.nr>k: s.H.deleteRows(s.nr-k,np.arange(k,s.nr,dtype=np.int32)); s.nr=k
    def run(s,it=2147483647):
        H=s.H; H.setOptionValue('simplex_iteration_limit',it); H.run(); s.nlp+=1; ms=H.getModelStatus()
        if ms not in (MS.kObjectiveBound,MS.kInfeasible,MS.kOptimal,MS.kIterationLimit): H.clearSolver(); H.run(); ms=H.getModelStatus()
        s.it+=H.getInfo().simplex_iteration_count
        return inf if ms in (MS.kObjectiveBound,MS.kInfeasible) else H.getInfo().objective_function_value
    def getb(s): B=s.H.getBasis(); return B
    def setb(s,B):
        if len(B.row_status)==s.nr: s.H.setBasis(B); return
        X=s.CB(); X.col_status=B.col_status; r=list(B.row_status); X.row_status=r[:s.nr]+[BAS]*(s.nr-len(r)); X.valid=True; s.H.setBasis(X)
    @staticmethod
    def pack(B): return bytes(SI[x] for x in B.col_status),bytes(SI[x] for x in B.row_status)
    def unpack(s,b): X=s.CB(); X.col_status=[ST[k] for k in b[0]]; X.row_status=[ST[k] for k in b[1]]; X.valid=True; return X
    TOP=4; TH=1
    def cands(s,x,lam=None):
        w=np.maximum(x[:s.nw],0); y=np.bincount(s.YI,w,s.ny); C=[]
        for l in range(s.nL):
            E=s.PY[l][y[s.PY[l]]>1e-5]
            if len(E)<2: continue
            W=np.zeros((s.nS,s.nT)); p=s.PP[l]; W[s.I[p],s.T[p]]=w[p]; r=W.sum(1); ct=W.sum(0); F=r.sum(); Dv=abs(W-np.outer(r,ct)/F)          # distance to rank one
            if Dv.sum()<1e-6*F: continue
            if 't' in s.kinds: d=Dv.sum(0); C+=[(d[t],l,1,int(t),rd(ct[t]/F)) for t in np.where(d>1e-3)[0]]
            if 'f' in s.kinds or 'g' in s.kinds:
                V=np.full((s.nS,s.nT),np.nan); V[s.I[p],s.T[p]]=-(s.c[p]-s.Mw[p]@lam); dW=W-np.outer(r,ct)/F
                for kd,nm in ((0,'f'),(1,'g')):
                    if nm not in s.kinds: continue
                    Z,D_,own,oth=(V,dW,r,ct) if kd==0 else (V.T,dW.T,ct,r)          # Z: rows = the side whose shares are weighted
                    use=np.where(oth>1e-2*F)[0]; use=use[np.argsort(-oth[use])][:s.TOP]; ex=np.unique(s.I[p] if kd==0 else s.T[p])
                    for a_ in range(len(use)):
                        for b_ in range(a_+1,len(use)):
                            f=Z[ex,use[a_]]-Z[ex,use[b_]]; ok=np.isfinite(f)
                            if ok.sum()<2: continue
                            lo,hi=f[ok].min(),f[ok].max(); f=np.where(ok,f,np.where(np.isfinite(Z[ex,use[a_]]),hi,lo))
                            if hi-lo<1e-6: continue
                            g=np.zeros(len(Z)); g[ex]=np.round((f-lo)/(hi-lo),3); dv=abs(g@D_).sum()
                            if dv<1e-3: continue
                            m=rd(g@own/F); th=-lo/(hi-lo); g=tuple(float(q) for q in g); key=(nm,int(use[a_]),int(use[b_])); C.append((dv,l,kd,g,m,key))
                            if .002<th<.998 and abs(th-m)>.03 and s.TH: C.append((dv,l,kd,g,rd(th),key+(0,)))
            if 'a' in s.kinds: d=Dv.sum(1); C+=[(d[i],l,0,int(i),rd(r[i]/F)) for i in np.where(d>1e-3)[0]]
        return C
    def branch(s,v,cuts,B,x):
        """chooses the split: known pseudocosts order the list, trial solves decide; returns (split,gains) or None if the point has rank one"""
        lam=np.array(s.H.getSolution().row_dual)[s.lk] if 'f' in s.kinds or 'g' in s.kinds else None; C=s.cands(x,lam)
        have={(c[0],c[1],pk4(c[2]),c[3]) for c in cuts if c[1]!=2}          # a split of the path is not made twice (it would change nothing); a finer value is taken instead
        if have: C=[z for z in (z if (z[1],z[2],pk4(z[3]),z[4]) not in have else finer(z,x,s) for z in C) if z is not None and (z[1],z[2],pk4(z[3]),z[4]) not in have]
        if not C: return None
        s.epv=min(s.ep,s.KE*max(s.CUT-v,1e-6)) if s.KE else s.ep
        me=[ (lambda z:(z[0]/z[1]) if z[1] else None)([sum(q[0] for k,q in s.pc.items() if k[3]==sd),sum(q[1] for k,q in s.pc.items() if k[3]==sd)]) for sd in (1,-1)]; L=[]
        for z in C:
            g=[]; rel=9
            for sd,mm in zip((1,-1),me): q=s.pc.get((z[1],z[2],pk(z),sd)); n=q[1] if q else 0; rel=min(rel,n); g.append(z[0]*((q[0]+ (mm or 1.))/(n+1) if q else (mm or 1.)))
            L.append((max(min(g[0],s.CUT-v),.05)*max(min(g[1],s.CUT-v),.05),rel,z,g))
        L.sort(key=lambda q:-q[0]); base=s.nr; best=None; bad=0
        if s.rule=='dev' and s.NC==1:
            L.sort(key=lambda q:-q[2][0])
        if s.rule in ('dev','devprod') and s.NC>1: L.sort(key=lambda q:-q[2][0])
        for k,(e,rel,z,g) in enumerate(L[:s.NC] if s.NC>0 else L):
            dv=[None,None]; won=True
            for jj in ((0,1) if g[0]<=g[1] else (1,0)):          # the half with the smaller expected gain first
                sg=(1,-1)[jj]; s.add([(z[1],z[2],z[3],z[4],sg)],cuts); s.setb(B); q=s.run(s.ITL); d=max(min(q,s.CUT)-v,0.); dv[jj]=d; s.cutdown(base); r=s.pc.setdefault((z[1],z[2],pk(z),sg),[0.,0]); r[0]+=d/z[0]; r[1]+=1
                if r[1]>40: r[0]*=.5; r[1]//=2
                if s.SKIP and dv[1-jj] is None and best is not None and s.score([d,s.CUT-v],z)<=best[0]: won=False; break          # cannot win any more, whatever the other half gives
            if won:
                sc=s.score(dv,z)
                if s.SKIP and v+min(dv)>=s.CUT-1e-9: best=(sc,z,dv); break          # both halves are closed
                won=best is None or sc>best[0]
            if won: best=(sc,z,dv); bad=0
            else:
                bad+=1
                if bad>=s.LOOK and (k+1>=len(L[:s.NC] if s.NC>0 else L) or L[k+1][1]>=s.REL): break
        if s.AL:          # other split points for the chosen variable
            z=best[1]; al=z[4]; l,kd,e=z[1],z[2],z[3]
            for a2 in map(rd,[.55*al,al+.35*(1-al)] if s.AL==1 else [.55*al] if s.AL==2 else [.2*al]):
                dv=[]
                for sg in (1,-1): s.add([(l,kd,e,a2,sg)],cuts); s.setb(B); q=s.run(s.ITL); dv.append(max(min(q,s.CUT)-v,0.)); s.cutdown(base)
                z2=(z[0],l,kd,e,a2); sc=s.score(dv,z2)
                if sc>best[0]: best=(sc,z2,dv)
        return best[1],best[2]
    rule='prod'; ep=.05; AL=0; SKIP=1; KE=0.; epv=None          # KE: the scale of the rule 'exp' is at most KE times the gap that is left (0: fixed scale ep)
    def score(s,dv,z):
        a,b=max(dv[0],0),max(dv[1],0)
        if s.rule=='prod': return max(a,s.ep)*max(b,s.ep)
        if s.rule=='min': return min(a,b)+.1*max(a,b)
        if s.rule=='dev': return z[0]                                   # only the distance to rank one
        if s.rule=='devprod': return z[0]**2*(max(a,s.ep)*max(b,s.ep))**.5
        if s.rule=='exp': e=s.epv or s.ep; return -(np.exp(-a/e)+np.exp(-b/e))      # estimated tree sizes, ep = gain for a factor e
    def dive(s,rng,kap=30.):
        """Knuth estimate of the size of the whole tree below the root: random child with probability ~exp(-gain/kap)"""
        cuts,B,v,w,tot=[],None,-1e9,1.,0.; d=0
        while True:
            s.cutdown(s.m0); s.add(cuts)
            if B is not None: s.setb(B)
            v=s.run(); tot+=w
            if v>=s.CUT: return tot,d
            x=np.array(s.H.getSolution().col_value); B=s.getb(); r=s.branch(v,cuts,B,x)
            if r is None: print('RANK ONE POINT',v); return tot,d
            z,dv=r; k=[j for j in (0,1) if v+dv[j]<s.CUT-1e-9]; tot+=w*(2-len(k))
            if not k: return tot,d+1
            p=np.exp(-np.array([dv[j] for j in k])/kap); p/=p.sum(); j=int(rng.choice(len(k),p=p)); w/=p[j]; cuts=cuts+[(z[1],z[2],z[3],float(z[4]),(1,-1)[k[j]])]; d+=1
    def solve(s,node,stop):
        """best-first from one node until stop() is true; returns (open nodes, processed, closed)"""
        heap=[(node[0],0)+tuple(node[1:])]; cnt=1; done=closed=0; s.rank1=[]
        while heap and not stop(done,heap):
            v,_,cuts,B=heapq.heappop(heap); s.cutdown(s.m0); s.add(cuts); 
            if B is not None: s.setb(s.unpack(B))
            v=max(v,s.run()); done+=1
            if v>=s.CUT: closed+=1; continue
            x=np.array(s.H.getSolution().col_value); B=s.getb(); r=s.branch(v,cuts,B,x)
            if r is None: s.rank1.append((v,cuts)); print('RANK ONE POINT',v,flush=True); continue
            z,dv=r; pb=s.pack(B)
            for sg,d in zip((1,-1),dv):
                if v+d>=s.CUT-1e-9: closed+=1; continue
                heapq.heappush(heap,(v+d,cnt,cuts+[(z[1],z[2],z[3],float(z[4]),sg)],pb)); cnt+=1
        return [(h[0],h[2],h[3]) for h in heap],done,closed
def main_dive():
    b,CUT,TL,seed=sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); kw=dict(x.split('=') for x in sys.argv[6:]); tag=kw.pop('tag','x'); kinds=kw.pop('kinds','t'); rule=kw.pop('rule','prod'); ep=float(kw.pop('ep','.05')); mx=int(kw.pop('mix','0')); P=build(b,CUT); P=mixes(P,P['cap'],mx==1) if mx else P; sl=float(kw.pop('slim','0')); AL_=int(kw.pop('AL','0')); P=slim(P,sl) if sl>0 else P; s=BB(P,kinds,**{k:int(v) for k,v in kw.items()}); s.rule,s.ep=rule,ep; s.AL=AL_; rng=np.random.default_rng(seed); t0=time.time(); E=[]
    while time.time()-t0<TL: E.append(s.dive(rng))
    T=np.array([e[0] for e in E]); d=np.array([e[1] for e in E]); print('%-10s dives %d depth mean %.1f max %d | log10 tree size: mean %.1f, log of mean %.1f lognormal %.1f | lps/node %.1f ms/lp %.1f'%(tag,len(E),d.mean(),d.max(),np.log10(T).mean(),np.log10(T.mean()),np.log10(T).mean()+1.15*np.log10(T).var(),s.nlp/max(d.sum(),1),1e3*(time.time()-t0)/s.nlp),flush=True)
if __name__=='__main__' and sys.argv[1]=='dive': main_dive()
elif __name__=='__main__':
    b,CUT,TL=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); kw=dict(x.split('=') for x in sys.argv[4:]); tag=kw.pop('tag','x'); kinds=kw.pop('kinds','t'); P=build(b,CUT); s=BB(P,kinds,**{k:int(v) for k,v in kw.items()}); t0=time.time(); nx=[8.]
    def stop(d,h):
        t=time.time()-t0
        if t>nx[0]: nx[0]*=1.6; print('%.0fs nodes %d open %d lps %d it/lp %.0f bound %.2f'%(t,d,len(h),s.nlp,s.it/max(s.nlp,1),h[0][0]),flush=True)
        return t>TL
    op,done,cl=s.solve((-1e9,[],None),stop); print(tag,'END nodes',done,'closed',cl,'open',len(op),'lps',s.nlp,'bound %.2f'%min([o[0] for o in op]+[CUT]),'%.0fs'%(time.time()-t0))

