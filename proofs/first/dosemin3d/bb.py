"""bb.py : bound of one node (cells of the six centres, one shot switched off) and the branch and bound.
Relaxation: every centre is a mixture of points p of its cell with weights in {0,1.6}^shots; LP by column generation.  Bound from the dual (lam,mu,nu), valid for ANY lam in [0,1], mu>=0, nu>=0:
 penalty >= sum lam - 2 sum mu - sum_c max_{p in cell c} sum_{shots s of c} 1.6 max(0, sum_i (lam_i-mu_i+nu) D_s,i(p) - nu CW_s)"""
import os,sys,time,ctypes as ct,numpy as np,highspy; from scipy.sparse import csc_matrix
R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../programs')); HERE=os.path.dirname(os.path.abspath(__file__)); SO=HERE+'/scratch/gmax.so'; X86=__import__('platform').machine() in('x86_64','AMD64') and sys.platform.startswith('linux'); ARCH,LIBS=('-march=native','-lmvec -lm') if X86 else ('-DPORTABLE','-lm')
if not os.path.exists(SO): os.makedirs(HERE+'/scratch',exist_ok=True); assert os.system(f'c++ -std=c++17 -O3 {ARCH} -shared -fPIC -o {SO} {HERE}/gmax.cpp {LIBS}')==0
Q=np.ascontiguousarray(np.load(R+'/runs/op/d3.npy'),dtype=float); nv=len(Q); assert Q.shape==(nv,38); L_=ct.CDLL(SO); dp=ct.POINTER(ct.c_double); P=lambda a:a.ctypes.data_as(dp); L_.setq(nv,P(Q)); L_.gmax.restype=ct.c_double
CT=np.array([52.8275134408581,244.563415022846]); SH=[(0,0),(1,0),(0,1),(1,1),(1,2),(0,3),(0,4),(1,5)]; CW=np.array([CT[t] for t,c in SH]); LO=np.array([78,57,98.]); HI=np.array([102,79,119.]); inf=highspy.kHighsInf
def vals(t,p): p=np.ascontiguousarray(p,dtype=float).reshape(-1,3); o=np.zeros((nv,len(p))); L_.vals(t,len(p),P(p),P(o)); return o
def gmax(c,types,K,lo,hi,tol,fl=0.,mx=20000):
    T=np.array(types,dtype=np.int32); K=np.array(K,dtype=float); lb=ct.c_double(); a=np.zeros(3); n=ct.c_int(); u=L_.gmax(len(T),T.ctypes.data_as(ct.POINTER(ct.c_int)),P(K),P(c),P(np.ascontiguousarray(lo)),P(np.ascontiguousarray(hi)),ct.c_double(tol),ct.c_double(fl),mx,ct.byref(lb),P(a),ct.byref(n)); return u,lb.value,a,n.value
L_.ascent.restype=ct.c_double
def ascent(c,types,K,lo,hi,p,itm=12):
    T=np.array(types,dtype=np.int32); K=np.array(K,dtype=float); p=np.array(p,dtype=float); v=L_.ascent(len(T),T.ctypes.data_as(ct.POINTER(ct.c_int)),P(K),P(c),P(np.ascontiguousarray(lo)),P(np.ascontiguousarray(hi)),P(p),itm); return v,p
L_.gmaxl.restype=ct.c_double
GB=[int(round(b-a)) for a,b in zip(LO,HI)]; GH=np.array([.5]*3); GP=np.array(np.meshgrid(*[LO[d]+.5+np.arange(GB[d]) for d in range(3)],indexing='ij')).reshape(3,-1).T.copy(); NG=len(GP); TBL=None
def tables():
    global TBL
    if TBL is None:
        f=HERE+'/scratch/d3tab.npy'
        if not os.path.exists(f):
            A=np.zeros((2,5,NG,nv),dtype=np.float32); fp=ct.POINTER(ct.c_float)
            for t in (0,1): L_.table(t,NG,P(GP),P(GH),A[t,0].ctypes.data_as(fp),A[t,1].ctypes.data_as(fp),A[t,4].ctypes.data_as(fp))
            np.save(f+'.%d.npy'%os.getpid(),A); os.replace(f+'.%d.npy'%os.getpid(),f)
        TBL=np.load(f,mmap_mode='r')
    return TBL
def gmax2(c,types,K,lo,hi,tol,fl=0.,mx=20000):
    """same result as gmax, by first excluding tiles of 1 mm with the tables (single precision, margin 2e-4)"""
    a0=np.maximum(0,np.floor(lo-LO+1e-9)).astype(int); a1=np.minimum(GB,np.ceil(hi-LO-1e-9)).astype(int); a1=np.maximum(a1,a0+1)
    if np.prod(a1-a0)<200: return gmax(c,types,K,lo,hi,tol,fl,mx)
    A=tables(); full=(a1-a0==GB).all(); I=slice(None) if full else np.arange(NG).reshape(GB)[a0[0]:a1[0],a0[1]:a1[1],a0[2]:a1[2]].ravel(); cf=c.astype(np.float32); ac=np.abs(cf); u=0.; v=0.
    if not full: # contiguous outer slabs first, then the rest
        s0=slice(a0[0]*GB[1]*GB[2],a1[0]*GB[1]*GB[2]); J=I-s0.start
    else: s0=slice(None); J=slice(None)
    for t,k in zip(types,K):
        B=A[t]; f=(B[0][s0]@cf)[J].astype(float)+k; g=sum(np.abs((B[d][s0]@cf)[J]) for d in (1,2,3))*.5; u=u+np.maximum(0,f+g+(B[4][s0]@ac)[J]+2e-4); v=v+np.maximum(0,f-2e-4)
    p=GP[I]; ins=((p>=lo)&(p<=hi)).all(1); best=max(0.,v[ins].max()) if ins.any() else 0.; thr=max(best+tol,fl); w=np.flatnonzero(u>thr); ar=p[ins][np.argmax(v[ins])] if ins.any() else .5*(lo+hi)
    if len(w)==0: return float(u.max()),best,ar,0
    q=p[w]; l=np.maximum(q-.5,lo); h=np.minimum(q+.5,hi); o=(h>=l).all(1); l,h=l[o],h[o]; pc=np.ascontiguousarray(.5*(l+h)); hh=np.ascontiguousarray(np.maximum(h-pc,pc-l)); T=np.array(types,dtype=np.int32); Kk=np.array(K,dtype=float); lb=ct.c_double(); arg=np.array(ar,dtype=float); n=ct.c_int()
    r=L_.gmaxl(len(T),T.ctypes.data_as(ct.POINTER(ct.c_int)),P(Kk),P(c),len(pc),P(pc),P(hh),ct.c_double(best),ct.c_double(tol),ct.c_double(fl),mx,ct.byref(lb),P(arg),ct.byref(n)); rest=np.delete(u,w); return max(r,float(rest.max()) if len(rest) else 0.),lb.value,arg,n.value
GR=np.array(np.meshgrid(*[np.linspace(0,1,7)]*3,indexing='ij')).reshape(3,-1).T
def shots(c,off): return [s for s in range(8) if SH[s][1]==c and s!=off]
def dual(y): return np.clip(y[:nv],0,1),np.maximum(0,-y[nv:2*nv]),max(0.,y[2*nv])
def bound(lam,mu,nu,cells,off,slack,cur=None,mx=None):
    """slack: total loss allowed for the six maxima together; what one centre does not use goes to the next"""
    c=lam-mu+nu; b=lam.sum()-2*mu.sum(); info=[]; KS=[k for k in range(6) if shots(k,off)]; KS.sort(key=lambda k:np.prod(cells[k][1]-cells[k][0])); info=[(0.,0.,cells[k][0],0) for k in range(6)]; left=slack; b0=b
    for j,k in enumerate(KS):
        S=shots(k,off); w=np.array([np.prod(cells[q][1]-cells[q][0])**.5+1e-9 for q in KS[j:]]); tol=max(1e-9,left*w[0]/w.sum()/1.6); base=0. if cur is None else cur[k]/1.6
        r=gmax2(c,[SH[s][0] for s in S],[-nu*CW[s] for s in S],cells[k][0],cells[k][1],tol,fl=base+tol,mx=mx or int(5000+8*np.prod(cells[k][1]-cells[k][0]))); info[k]=r; b-=1.6*r[0]; left-=1.6*max(0,r[0]-max(base,r[1]))
        if left<-slack and mx is None: return -9.,info      # hopeless at this size
    return b-1e-9,info
def node(cells,off,T,cols0=(),itmax=80,full=False,tiny=0.,nobound=False,delta=0.):
    """(bound, LP value, columns used [(centre,mask,p,weight)], number of LPs); stops when bound > T or LP value < T"""
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); nr=2*nv+1+6; L=highspy.HighsLp(); L.num_col_=nv; L.num_row_=nr; L.col_cost_=np.ones(nv); L.col_lower_=np.zeros(nv); L.col_upper_=np.full(nv,inf); L.row_lower_=np.r_[np.full(nv,1.+delta),np.full(nv,-inf),0,np.full(6,-inf)]; L.row_upper_=np.r_[np.full(nv,inf),np.full(nv,2.),inf,np.ones(6)]; L.a_matrix_.format_=highspy.MatrixFormat.kColwise; L.a_matrix_.start_=np.arange(nv+1); L.a_matrix_.index_=np.arange(nv); L.a_matrix_.value_=np.ones(nv); h.passModel(L)
    cols=[]; keys=set()
    def add(k,mask,p):
        ky=(k,mask,tuple(np.round(p,9)))
        if ky in keys: return 0
        keys.add(ky); d=0; e=0
        for s in mask: v=1.6*vals(SH[s][0],p)[:,0]; d=d+v; e+=v.sum()-1.6*CW[s]
        h.addCol(0.,0.,inf,2*nv+2,np.r_[np.arange(2*nv+1),2*nv+1+k].astype(np.int32),np.r_[d,d,e,1.]); cols.append((k,mask,np.array(p))); return 1
    for k,mask,p in cols0:
        if (p>=cells[k][0]).all() and (p<=cells[k][1]).all(): add(k,mask,p)
    G=[]
    for k in range(6): p=cells[k][0]+GR*(cells[k][1]-cells[k][0]); G.append((p,{s:vals(SH[s][0],p) for s in shots(k,off)}))
    y=np.r_[np.ones(nv),np.zeros(nv+7)]; best=-9.; bd=None; ob=9e9; x=[]; nb=0
    if cols: h.run(); ob=h.getObjectiveValue(); y=np.array(h.getSolution().row_dual); x=np.array(h.getSolution().col_value)[nv:]
    for it in range(itmax):
        if ob<T and not full: break
        lam,mu,nu=dual(y); c=lam-mu+nu; new=0; rc=0.
        for k in range(6):
            p,D=G[k]
            if not D: continue
            V={s:np.maximum(0,c@D[s]-nu*CW[s]) for s in D}; v=1.6*sum(V.values()); cur=max(0.,-y[2*nv+1+k]) if len(x) else 0.; S=list(D); o=[]
            for j in np.argsort(-v):
                if v[j]<=max(0,.7*v.max()) or len(o)==3: break
                if all(abs(GR[j]-GR[i]).max()>.2 for i in o): o.append(j)
            bs=v.max()
            for j in o:
                q=p[j]
                if len(x): u,q=ascent(c,[SH[s][0] for s in S],[-nu*CW[s] for s in S],cells[k][0],cells[k][1],q); u*=1.6
                else: u=v[j]
                bs=max(bs,u)
                if u>cur+1e-8: new+=add(k,tuple(s for s in S if c@vals(SH[s][0],q)[:,0]-nu*CW[s]>0),q)
            rc+=max(0,bs-cur)
        low=ob-rc         # estimate of the bound
        if not nobound and len(x) and (new==0 or low>T+(.3+.4*nb)*(ob-T) or full and rc<1e-6):
            cu=[max(0.,-y[2*nv+1+k]) for k in range(6)]; b,info=bound(lam,mu,nu,cells,off,6e-6 if full else max(1e-7,.8*(low-T)),cu,mx=20000 if full else None); nb+=1
            if b>best: best=b; bd=(lam,mu,nu)
            if best>T and not full: break
            for k in range(6):
                if info[k][1]>0:
                    S=shots(k,off); a=info[k][2]; m=tuple(s for s in S if c@vals(SH[s][0],a)[:,0]-nu*CW[s]>0)
                    if m and 1.6*info[k][1]>max(0,-y[2*nv+1+k])+1e-8: new+=add(k,m,a)
            if new==0 or nb==2 and not full: break
        if new==0 and ob<T+tiny: break
        h.run(); ob=h.getObjectiveValue(); so=h.getSolution(); y=np.array(so.row_dual); x=np.array(so.col_value)[nv:]
        if ob<T+tiny and it>6 and not full: break
    if bd is None: bd=dual(y)
    if len(x)<len(cols): x=np.r_[x,np.zeros(len(cols)-len(x))]
    return best,ob,[(k,m,p,a) for (k,m,p),a in zip(cols,x)],it+1,bd
def split(cells,cols,off):
    """cut between two groups of the LP's positions: largest between-group variance over centres, axes and cuts; cut in the middle of the gap"""
    best=None
    for k in range(6):
        z=[(p,a*len(m)) for c,m,p,a in cols if c==k and a>1e-9]
        if len(z)<2: continue
        X=np.array([p for p,a in z]); W=np.array([a for p,a in z])
        for d in range(3):
            i=np.argsort(X[:,d]); x=X[i,d]; w=W[i]; cw=np.cumsum(w)[:-1]; cx=np.cumsum(w*x)[:-1]; tw=w.sum(); tx=(w*x).sum(); s=cw*(tw-cw)/tw*((tx-cx)/(tw-cw)-cx/cw)**2; j=int(np.argmax(s+1e-3*np.diff(x)))
            if best is None or s[j]>best[0]: best=(s[j],k,d,.5*(x[j]+x[j+1]))
    if best is None or best[0]<1e-14:      # no spread : widest cell
        k,d=max(((k,d) for k in range(6) for d in range(3)),key=lambda q:cells[q[0]][1][q[1]]-cells[q[0]][0][q[1]]); m=.5*(cells[k][0][d]+cells[k][1][d])
    else: _,k,d,m=best
    lo,hi=cells[k]; w=hi[d]-lo[d]; m=min(max(m,lo[d]+.15*w),hi[d]-.15*w); m=float(np.round(m*2**20)/2**20); a=(lo.copy(),hi.copy()); b=(lo.copy(),hi.copy()); a[1][d]=m; b[0][d]=m; return k,a,b
def groups(off):
    """centres that carry the same shots are interchangeable; the empty centre is left out"""
    g={}
    for k in range(6):
        t=tuple(SH[s][0] for s in shots(k,off))
        if t: g.setdefault(t,[]).append(k)
    return [v for v in g.values() if len(v)>1]
def tight(cells,off):
    """in every group the solutions can be numbered so that the first coordinates increase: cells shrink accordingly; None if nothing is left"""
    C=[(a.copy(),b.copy()) for a,b in cells]
    for g in groups(off):
        for i,j in zip(g,g[1:]): C[j][0][0]=max(C[j][0][0],C[i][0][0])
        for i,j in list(zip(g,g[1:]))[::-1]: C[i][1][0]=min(C[i][1][0],C[j][1][0])
        if any(C[k][0][0]>C[k][1][0] for k in g): return None
    return C
