"""Cuts for one pool l under splits of that pool (cond), adaptive cells.
Points: mix q (sum 1), deliveries x_t for t in S and x_R = the sum over the other terminals of the pool, w_it=q_i x_t, V_jt>=0 the other flows into t in S.
A cell is a box lo<=x<=hi; with w_it = lo_t q_i + (hi_t-lo_t) r_it, 0<=r_it<=q_i, every condition is a linear row  rq.q + rr.r + rv.V <= 0  (homogeneous in the weight of the cell, sum q = 1).
Row kinds: D terminal limit, Q quality, P pool limit, S supply;  splits: kind 1 (share of terminal e in the deliveries, side sg): H,k,i: q_i sg (x_e - al sum x) <= 0;  kind 0 (share of source e in the mix):
f_i=sg(1[i=e]-al): U,k,t: sum f_i r_it <= 0  (f.q (x_t-lo)<=0),  W,k,t: sum f_i (q_i-r_it) <= 0  (f.q (hi-x_t)<=0);  X,k1,k0: product of both factors, >= 0.
cert(): for multipliers y>=0 of the rows of every cell:  c_jt <= sum y rv,  d >= max_i [ b_i + sum_t lo_t a_it - (y rq)_i + sum_t max(0,(hi-lo)_t a_it - (y rr)_it) ]  in every cell."""
from cutlib import *
class Pool:
    def __init__(s,D,C,l,skip=()):
        s.D,s.C,s.l=D,C,l; s.arcs=sorted(a for a in C.X if a[0]==l); s.T=[a[1] for a in s.arcs]; s.skip=set(skip); s.il=C.S[s.arcs[0]].il; s.ni=len(s.il); s.jq=C.ix[s.arcs[0]][2]; s.pos=np.full(D['nS'],-1); s.pos[s.il]=np.arange(s.ni); s.hot={}; s.X=np.array([C.X[a] for a in s.arcs]); s.pw=[C.ix[a][0] for a in s.arcs]; s.oth=[C.ix[a][1] for a in s.arcs]; s.wr=[s.pos[D['I'][p]] for p in s.pw]
class Rows:
    """rows of a cell for the block (pool p, active terminals act, splits cond)"""
    def __init__(s,p,act,cond):
        D=p.D; s.p=p; s.act=act; s.S=[p.T[a] for a in act]; s.nT=len(act); s.rest=[a for a in range(len(p.T)) if a not in act]; s.m=s.nT+(1 if s.rest else 0); s.ni=p.ni; s.cond=cond; s.Q=[D['Q'][t] for t in s.S]; s.tu=D['tu'][s.S]; s.su=D['su'][p.il]; s.pc=D['pc'][p.l]; s.X=np.r_[p.X[act],[min(p.X[s.rest].sum(),s.pc)] if s.rest else []]; s.G=[q[:,p.il] for q in s.Q]
        s.f=[]; s.g=[]
        for l,kd,e,al,sg in cond:
            if kd==0: s.f.append(sg*((p.il==e)-al)); s.g.append(None)
            else: t=p.T.index(e); z=np.full(s.m,-al); z[act.index(t) if t in act else s.nT]+=1.; s.g.append(sg*z); s.f.append(None)
        s.keep=[k for k,c in enumerate(cond) if c[1]==1 and c[2] not in s.S]
        for k in s.keep:          # a split on a terminal that is not active: its share cannot be told from the rest
            s.g[k]=None
    def row(s,z,lo,hi):
        ni,m=s.ni,s.m; w=hi-lo; rq=np.zeros(ni); rr=np.zeros((ni,m)); k=z[0]; rv=None
        if k=='D': a=z[1]; rq+=lo[a]-s.tu[a]; rr[:,a]=w[a]; rv=('D',a)
        elif k=='Q': a,b=z[1:]; rq+=lo[a]*s.G[a][b]; rr[:,a]=w[a]*s.G[a][b]; rv=('Q',a,b)
        elif k=='P': rq+=lo.sum()-s.pc; rr+=w[None]
        elif k=='S': i=z[1]; rq-=s.su[i]; rq[i]+=lo.sum(); rr[i]=w; rv=('S',i)
        elif k=='H': _,c,i=z; g=s.g[c]; rq[i]=g@lo; rr[i]=g*w
        elif k=='U': _,c,t=z; rr[:,t]=s.f[c]
        elif k=='W': _,c,t=z; rq+=s.f[c]; rr[:,t]=-s.f[c]
        elif k=='X': _,c1,c0=z; f,g=s.f[c0],s.g[c1]; rq-=f*(g@lo); rr-=f[:,None]*(g*w)[None]
        return rq,rr,rv
    def vio(s,lo,hi,q,r,vj,V,have):
        """most violated missing rows at a cell solution"""
        w=lo[None]*q[:,None]+(hi-lo)[None]*r; R=[]; th=q.sum(); a0=0; ex=np.zeros(s.ni)
        for a in range(s.nT):
            v=V[a]; g=s.G[a]@w[:,a]+s.Q[a][:,vj[a]]@v; b=int(np.argmax(g)); R.append((g[b],('Q',a,b))); R.append((w[:,a].sum()+v.sum()-s.tu[a]*th,('D',a))); po=s.p.pos[vj[a]]; k=po>=0; ex+=np.bincount(po[k],v[k],s.ni)
        g=w.sum(1)+ex-s.su*th; b=int(np.argmax(g)); R.append((g[b],('S',b))); R.append((w.sum()-s.pc*th,('P',0)))
        for c in range(len(s.cond)):
            if s.g[c] is not None:
                g=w@s.g[c]; b=int(np.argmax(g)); R.append((g[b],('H',c,b)))
                for c0 in range(len(s.cond)):
                    if s.f[c0] is not None: R.append((-(s.f[c0]@w@s.g[c]),('X',c,c0)))
            elif s.f[c] is not None: g=(s.f[c]@r); b=int(np.argmax(g)); R.append((g[b]*(hi-lo)[b],('U',c,b))); g=s.f[c]@q-g; b=int(np.argmax(g)); R.append((g[b]*(hi-lo)[b],('W',c,b)))
        return [z for v,z in R if v>1e-5 and z not in have]
def cert(B,al,be,cells):
    """B: Rows, cells: (lo,hi,{row: multiplier}); returns c (all sources x active terminals), d"""
    p=B.p; nS=p.D['nS']; cm=np.full((nS,B.nT),np.inf); d=-np.inf
    for lo,hi,Y in cells:
        eq=np.zeros(B.ni); er=np.zeros((B.ni,B.m)); G=np.zeros((nS,B.nT))
        for z,y in Y.items():
            assert y>=0; rq,rr,rv=B.row(z,lo,hi); eq+=y*rq; er+=y*rr
            if rv is None: continue
            if rv[0]=='D': G[:,rv[1]]+=y
            elif rv[0]=='Q': G[:,rv[1]]+=y*B.Q[rv[1]][rv[2]]
            else: G[p.il[rv[1]]]+=y
        cm=np.minimum(cm,G); d=max(d,float((be+al@lo-eq+np.maximum(al*(hi-lo)[None]-er,0.).sum(1)).max()))
    return cm,d
def cover(lo,hi,cells):
    """the cells come from halving the box again and again: checked by undoing it"""
    if len(cells)==1: return np.all(cells[0][0]<=lo+1e-12) and np.all(cells[0][1]>=hi-1e-12)
    for t in range(len(lo)):
        for m in sorted({float(c[0][t]) for c in cells}|{float(c[1][t]) for c in cells}):
            if not lo[t]<m<hi[t]: continue
            A=[c for c in cells if c[1][t]<=m]; Z=[c for c in cells if c[0][t]>=m]
            if len(A)+len(Z)==len(cells) and A and Z: h=hi.copy(); h[t]=m; l=lo.copy(); l[t]=m; return cover(lo,h,A) and cover(l,hi,Z)
    return False
class CondSep:
    def __init__(s,D,C,skip=()): s.D,s.C=D,C; s.P=[Pool(D,C,l,skip) for l in range(D['nL'])]; s.ns=0; s.nit=0; s.tm=0.
    def sep(s,x,l,cond=(),LM=8,tol=.02,dev=.02,sub=None,stall=.05):
        D=s.D; p=s.P[l]; I=D['I']; nS=D['nS']; ni=p.ni; W=np.zeros((ni,len(p.T)))
        for a,q_ in enumerate(p.pw): W[p.wr[a],a]=np.maximum(x[q_],0)
        q=np.maximum(x[p.jq],0); q=q/q.sum(); fl=W.sum(0)
        if fl.sum()<1e-2 or abs(W-q[:,None]*fl[None]).max()<dev: return None
        act=[a for a in range(len(p.T)) if fl[a]>1e-2 and (sub is None or p.T[a] in sub)]
        if not act: return None
        cond=[c for c in cond if c[0]==l and c[1]<2]; B=Rows(p,act,cond); m=B.m; nT=B.nT; WW=np.c_[W[:,act],W[:,B.rest].sum(1)] if B.rest else W[:,act]
        Vb=[np.bincount(I[p.oth[a]],np.maximum(x[p.oth[a]],0),nS) for a in act]; vj=[np.where(v>1e-7)[0] for v in Vb]; nv=[len(v) for v in vj]; cv=np.cumsum([0]+nv); NV=cv[-1]
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); n0=ni*m+ni+NV+1; one=n0-1; h=n0-1; rhs=np.r_[WW.ravel(),q,np.concatenate([v[j] for v,j in zip(Vb,vj)]) if NV else [],1.]; cst=np.r_[np.ones(ni*m),np.full(ni,B.X.max()),np.ones(NV)]
        lp=highspy.HighsLp(); lp.num_col_=2*h; lp.num_row_=n0; lp.col_cost_=np.r_[cst,cst]; lp.col_lower_=np.zeros(2*h); lp.col_upper_=np.full(2*h,inf); lp.row_lower_=rhs; lp.row_upper_=rhs; lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=np.arange(2*h+1); lp.a_matrix_.index_=np.r_[np.arange(h),np.arange(h)]; lp.a_matrix_.value_=np.r_[np.ones(h),-np.ones(h)]; H.passModel(lp); nc=ni+ni*m+NV; N=[2*h,n0]; leaves=[]
        i_=np.arange(ni); t_=np.arange(m); st0=np.r_[np.arange(ni)*(m+2),ni*(m+2)+np.arange(ni*m+NV)]; ix0=np.r_[np.concatenate([np.r_[i*m+t_,ni*m+i,one] for i in range(ni)]),np.arange(ni*m),ni*m+ni+np.arange(NV)]
        def addrows(R): st=np.cumsum([0]+[len(r[0]) for r in R]); H.addRows(len(R),np.full(len(R),-inf),np.zeros(len(R)),int(st[-1]),st[:-1].astype(np.int32),np.concatenate([r[0] for r in R]).astype(np.int32),np.concatenate([r[1] for r in R]).astype(float)); N[1]+=len(R)
        def put(c,Z):
            R=[]
            for z in Z:
                rq,rr,rv=B.row(z,c['lo'],c['hi']); vc=np.zeros(NV)
                if rv is not None:
                    if rv[0]=='D': vc[cv[rv[1]]:cv[rv[1]+1]]=1.
                    elif rv[0]=='Q': vc[cv[rv[1]]:cv[rv[1]+1]]=B.Q[rv[1]][rv[2]][vj[rv[1]]]
                    else:
                        for a in range(nT): vc[cv[a]:cv[a+1]]=(vj[a]==p.il[rv[1]])
                v=np.r_[rq,rr.ravel(),vc]; k=np.where(v!=0)[0]
                if len(k)==0: continue
                c['rows'][z]=N[1]+len(R); R.append((c['c0']+k,v[k]))
            if R: addrows(R)
        def leaf(lo,hi,need):
            c=dict(lo=lo,hi=hi,c0=N[0],rows={}); va=np.r_[np.tile(np.r_[lo,1.,1.],ni),np.tile(hi-lo,ni),np.ones(NV)]; H.addCols(nc,np.zeros(nc),np.zeros(nc),np.full(nc,inf),len(ix0),st0.astype(np.int32),ix0.astype(np.int32),va); N[0]+=nc; k=ni*m
            H.addRows(k,np.full(k,-inf),np.zeros(k),2*k,(2*np.arange(k)).astype(np.int32),np.c_[c['c0']+np.repeat(i_,m),c['c0']+ni+np.arange(k)].ravel().astype(np.int32),np.tile([-1.,1.],k)); N[1]+=k; put(c,need); leaves.append(c); return c
        hot=[('Q',a,b) for a in range(nT) for b in p.hot.get(B.S[a],[])]; leaf(np.zeros(m),B.X.copy(),[('D',a) for a in range(nT)]+[('P',0)]+hot+[('H',c,i) for c in range(len(cond)) if B.g[c] is not None for i in range(ni)]); hist=[]; sol=None
        while True:
            for _ in range(30):
                H.run(); s.nit+=H.getInfo().simplex_iteration_count
                if H.getModelStatus()!=MS.kOptimal: return None
                sol=np.array(H.getSolution().col_value); new=0
                for c in leaves:
                    if c.get('dead'): continue
                    z=sol[c['c0']:c['c0']+nc]; th=c['th']=z[:ni].sum()
                    if th<1e-7: continue
                    r=z[ni:ni+ni*m].reshape(ni,m); c['q']=z[:ni]; c['w']=c['lo'][None]*z[:ni,None]+(c['hi']-c['lo'])[None]*r; Z=B.vio(c['lo'],c['hi'],z[:ni],r,vj,[z[ni+ni*m+cv[a]:ni+ni*m+cv[a+1]] for a in range(nT)],c['rows'])
                    if Z:
                        put(c,Z); new+=len(Z)
                        for y in Z:
                            if y[0]=='Q': h_=p.hot.setdefault(B.S[y[1]],[]); (y[2] in h_) or len(h_)>=4 or h_.append(y[2])
                if not new: break
            ob=H.getInfo().objective_function_value; hist.append(ob); live=[c for c in leaves if not c.get('dead')]
            if len(live)>=LM or len(hist)>5 and hist[-1]-hist[-5]<stall*hist[-1]+1e-3: break
            best=(1e-4,None,0)
            for c in live:
                if c['th']<1e-6: continue
                dv=abs(c['w']-c['q'][:,None]*c['w'].sum(0)[None]/c['th']).sum(0); t=int(np.argmax(dv))
                if dv[t]>best[0]: best=(dv[t],c,t)
            _,c,t=best
            if c is None: break
            lo,hi=c['lo'],c['hi']; v=c['w'][:,t].sum()/c['th']; v=float(np.clip(v,lo[t]+.1*(hi[t]-lo[t]),hi[t]-.1*(hi[t]-lo[t]))); v=float(np.round(v,2)) if hi[t]-lo[t]>1 else v; c['dead']=1; H.changeColsBounds(nc,np.arange(c['c0'],c['c0']+nc,dtype=np.int32),np.zeros(nc),np.zeros(nc)); h1=hi.copy(); h1[t]=v; l2=lo.copy(); l2[t]=v; nd=list(c['rows']); leaf(lo.copy(),h1,nd); leaf(l2,hi.copy(),nd)
        s.ns+=1; s.info=(len(live),len(hist),hist[0],ob,N[1],N[0])
        if ob<tol: return None
        y=np.array(H.getSolution().row_dual); al=y[:ni*m].reshape(ni,m); be=y[ni*m:ni*m+ni]; CE=[(c['lo'],c['hi'],{z:-y[r] for z,r in c['rows'].items() if y[r]<0}) for c in live]; cm,d=cert(B,al,be,CE)
        k=[];v=[]
        for a in range(len(p.T)): k.append(p.pw[a]); v.append(al[p.wr[a],act.index(a) if a in act else nT])
        for j,a in enumerate(act): o=p.oth[a]; k.append(o); v.append(cm[I[o],j])
        k.append(p.jq); v.append(be); k=np.concatenate(k); v=np.concatenate(v)
        if len(np.unique(k))<len(k): u,j=np.unique(k,return_inverse=True); v=np.bincount(j,v); k=u
        g=abs(v)>1e-9; used=sorted({z[1] for c in CE for z in c[2] if z[0] in 'HUW'}|{q_ for c in CE for z in c[2] if z[0]=='X' for q_ in z[1:]}); return dict(k=k[g],v=v[g],d=d,ob=ob,vio=float(v@x[k]-d),l=l,act=act,al=al,be=be,cells=CE,cond=cond,used=[cond[j] for j in used])
