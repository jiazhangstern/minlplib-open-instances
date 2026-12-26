"""tracer form for the waterund family, read from the model file. python wtg.py name : root LP values, listed point checked on every row"""
import sys,time,collections; from nl import *; import highspy, scipy.sparse as sp; INF=highspy.kHighsInf
class Net:
    def __init__(s,nm):
        P=s.P=read(nm); X=s.X=min([np.array(solx(P,d),float) for d in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 1e99); s.UB=objective(P,X); g={j:float(c) for j,c in dict(P.g).items() if c}; assert P.sense=='min' and set(g.values())=={1.}
        R=[]; 
        for k in range(P.m): R.append(({t:c for t,c in full_poly(P,k).items() if c},P.cl[k],P.cu[k]))
        un={}; s.load=collections.defaultdict(list); used=set()
        for r,(p,a,b) in enumerate(R):                                    # F*(Cin-Cout)=-L
            if len(p)==2 and all(len(t)==2 for t in p) and a==b:
                (t1,c1),(t2,c2)=p.items(); F=(set(t1)&set(t2)).pop(); o={c:(set(t)-{F}).pop() for t,c in p.items()}; s.load[F].append((o[1.],o[-1.],-a)); used.add(r)
        s.Fv=list(s.load); s.nu=len(s.Fv); s.nk=len(s.load[s.Fv[0]]); cin={}; cout={}; s.L=np.zeros((s.nu,s.nk))
        for i,F in enumerate(s.Fv):
            for k,(ci,co,l) in enumerate(s.load[F]): cin[ci]=(i,k); cout[co]=(i,k); s.L[i,k]=l
        s.cin,s.cout=cin,cout; Fi={F:i for i,F in enumerate(s.Fv)}; s.org={}; s.dst={}; comp=collections.defaultdict(lambda:np.zeros(s.nk)); s.sink=[]; s.mx=[]; sinkrow={}
        for r,(p,a,b) in enumerate(R):                                    # contaminant balances of mixers and demands
            q=[t for t in p if len(t)==2]
            if r in used or len(q)<2: continue
            ci=[(t,x) for t in q for x in t if x in cin]
            if ci: (_,x),=ci; d,k=('u',cin[x][0]),cin[x][1]; q=[t for t in q if x not in t]
            else:
                ks={cout[x][1] for t in q for x in t if x in cout}; k,=ks; arcs=frozenset(x for t in q for x in t if x not in cout); d=('s',sinkrow.setdefault(arcs,len(sinkrow))); s.mx.append((d[1],k,-a)); assert b>1e19
            for t in q: x,=[x for x in t if x in cout]; f,=[y for y in t if y!=x]; s.org[f]=('u',cout[x][0]); s.dst[f]=d
            for t,c in p.items():
                if len(t)==1: comp[t[0]][k]=-c; s.dst[t[0]]=d
            used.add(r)
        s.ns=len(sinkrow); s.dem={}; s.sup=[]; s.waste={}
        for r,(p,a,b) in enumerate(R):                                    # pure fresh water has no term in the contaminant rows: read its target from the flow balance
            if r in used or len(p)<3: continue
            v=[t[0] for t in p]; w=[x for x in v if g.get(x)==1. and x not in s.dst]
            if not w: continue
            fj=[x for x in v if x in Fi]; d=[('u',Fi[x]) for x in fj] or list({s.dst[x] for x in v if x in s.dst and s.dst[x][0]=='s'}); assert len(d)==1 and len(w)==1; s.dst[w[0]]=d[0]
        for r,(p,a,b) in enumerate(R):                                    # flow balances
            if r in used or len(p)<3: continue
            v=[t[0] for t in p]; assert all(len(t)==1 for t in p)
            fj=[x for x in v if x in Fi]
            if fj:
                rest=[x for x in v if x!=fj[0]]; out=sum(s.org.get(x)==('u',Fi[fj[0]]) for x in rest)
                if out>=s.nu:
                    for x in rest:
                        if x not in s.org: s.org[x]=('u',Fi[fj[0]]); s.dst[x]=('w',0)
                used.add(r)
            elif all(x in s.dst and s.dst[x][0]=='s' for x in v) and len({s.dst[x] for x in v})==1: s.dem[s.dst[v[0]][1]]=-a; assert a==b; used.add(r)
            else:
                i=len(s.sup); s.sup.append(-a); assert a==b; used.add(r)
                for x in v: s.org[x]=('q',i); s.dst.setdefault(x,('w',0))
        fr={}
        for x in range(P.n):
            if x in s.dst and x not in s.org: s.org[x]=('f',fr.setdefault(tuple(comp[x]),len(fr))); assert g.get(x)==1.
        s.nf=len(fr); s.nq=len(s.sup); s.no=s.nf+s.nq; s.C0=np.zeros((s.no,s.nk))
        for c,i in fr.items(): s.C0[i]=c
        for x,o in s.org.items():
            if o[0]=='q' and s.dst[x][0]!='w': s.C0[s.nf+o[1]]=comp[x]
        s.ubc={}
        for r,(p,a,b) in enumerate(R):
            if r not in used:
                (t,c),=p.items(); assert len(p)==1 and c>0 and a<-1e19; s.ubc[t[0]]=b/c
        s.D=[('u',i) for i in range(s.nu)]+[('s',i) for i in range(s.ns)]+[('w',0)]; s.arc=collections.defaultdict(list); [s.arc[s.org[x],s.dst[x]].append(x) for x in s.org]; assert len(s.org)==len(s.dst); assert max(len(z) for z in s.arc.values())<=4
        left=set(range(P.n))-set(s.org)-set(s.Fv)-set(cin)-set(cout); assert all(s.ubc.get(j)==0 and P.lb[j]==0 for j in left) and not any(j in left for r,(p,_,_) in enumerate(R) if r in used for t in p for j in t),left   # unused variables fixed at zero
        s.Ci=np.array([[s.ubc.get(c[0],np.inf) for c in s.load[F]] for F in s.Fv]); s.Co=np.array([[s.ubc.get(c[1],np.inf) for c in s.load[F]] for F in s.Fv])
class M:
    def __init__(s): s.lo=[];s.hi=[];s.c=[];s.n={};s.R=[];s.x=[]
    def var(s,k,l,h,c=0.,x=0.): s.n[k]=len(s.lo); s.lo.append(float(l));s.hi.append(float(h));s.c.append(c);s.x.append(float(x)); return s.n[k]
    def row(s,d,a,b): s.R.append((d,float(a),float(b)))
    def mat(m):
        if not hasattr(m,'A') or m.A.shape[0]!=len(m.R):
            st=[0];ii=[];vv=[]
            for d,_,_ in m.R: ii+=list(d);vv+=list(d.values());st.append(len(ii))
            m.A=sp.csr_matrix((np.array(vv),np.array(ii),np.array(st)),shape=(len(m.R),len(m.lo)))
        return m.A
    def lp(s):
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); lp=highspy.HighsLp(); A=s.mat(); lp.num_col_=len(s.lo); lp.num_row_=len(s.R); lp.col_cost_=np.array(s.c); lp.col_lower_=np.array(s.lo); lp.col_upper_=np.array(s.hi); lp.row_lower_=np.array([r[1] for r in s.R]); lp.row_upper_=np.array([r[2] for r in s.R]); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; h.passModel(lp); return h
def build(N,tracer=True,box=None,cap=None,rows=True,ext=1):
    """valid relaxation in (f, F, C, y, w, q); box: ranges for ('F',j,d),('y',o,j),('C',j,k)"""
    m=M(); box=box or {}; g=lambda k,l,h:(max(l,box[k][0]) if h>0 else 0.,min(h,box[k][1])) if k in box else (l,h); X=N.X; U=range(N.nu); K=range(N.nk); D=range(len(N.D)); val=lambda o,d:sum(X[x] for x in N.arc.get((o,d),[])); W=len(N.D)-1
    ow=[('f',i) for i in range(N.nf)]+[('q',i) for i in range(N.nq)]; tot=cap or 1000.; Fl=np.array([[val(('u',j),N.D[l]) for l in D] for j in U]); assert (N.L>=0).all(); Fl[U,U]=0.; Fj=Fl.sum(1);      # flows of a unit into itself can be dropped: same outlet, same cost, and the inlet concentration only falls because loads are >=0
    T=np.diag(Fj)-Fl[:,:N.nu].T; S=N.no+N.nu; Y=np.zeros((S,N.nu))
    for o in range(N.no): Y[o]=np.linalg.solve(T,np.array([val(ow[o],N.D[j]) for j in U]))
    for i in U: Y[N.no+i]=np.linalg.solve(T,np.eye(N.nu)[i])
    B=np.vstack([N.C0,N.L]); co=Y.T@B
    TM=[N.ubc[F_] for F_ in N.Fv]; assert np.isfinite(TM).all(); dc=[min(tot,TM[l] if l<N.nu else N.dem[l-N.nu] if l<W else 1e9) for l in D]      # throughput limits of the units and demand sizes, straight from the model: they cap every arc
    sc_=[N.sup[i[1]] if i[0]=='q' else 1e9 for i in ow]
    fw={(o,l):m.var(('f',o,l),*g(('f',o,l),0,0 if ow[o][0]=='f' and l==W else min(tot,dc[l],sc_[o])),1. if ow[o][0]=='f' else 0.,val(ow[o],N.D[l])) for o in range(N.no) for l in D}
    F={(j,l):m.var(('F',j,l),*g(('F',j,l),0,min(tot,dc[l],TM[j]) if l!=j and N.arc.get((('u',j),N.D[l])) else 0),0.,Fl[j,l]) for j in U for l in D}
    C={(j,k):m.var(('C',j,k),*g(('C',j,k),0,N.Co[j,k]),0.,co[j,k]) for j in U for k in K}
    q={(j,l,k):m.var(('q',j,l,k),0,INF,0.,co[j,k]*Fl[j,l]) for j in U for l in D for k in K}
    for s in range(N.nq): m.row({fw[N.nf+s,l]:1. for l in D},N.sup[s],N.sup[s])
    for j in U:
        d={fw[o,j]:1. for o in range(N.no)}
        for h in U: d[F[h,j]]=1.
        for l in D: d[F[j,l]]=d.get(F[j,l],0.)-1.
        m.row(d,0,0)
        for k in K:
            d={fw[o,j]:N.C0[o,k] for o in range(N.no) if N.C0[o,k]}
            for h in U: d[q[h,j,k]]=1.
            e=dict(d)
            for l in D: d[q[j,l,k]]=d.get(q[j,l,k],0.)-1.
            m.row(d,-N.L[j,k],-N.L[j,k])
            if np.isfinite(N.Ci[j,k]):
                for l in D: e[F[j,l]]=e.get(F[j,l],0.)-N.Ci[j,k]
                m.row(e,-INF,0.)
    for s in range(N.ns):
        d={fw[o,N.nu+s]:1. for o in range(N.no)}; [d.__setitem__(F[h,N.nu+s],1.) for h in U]; m.row(d,N.dem[s],N.dem[s])
    for s,k,z in N.mx: d={fw[o,N.nu+s]:N.C0[o,k] for o in range(N.no) if N.C0[o,k]}; [d.__setitem__(q[h,N.nu+s,k],1.) for h in U]; m.row(d,-INF,z)
    def mc(z,a,b):
        la,ha,lb,hb=m.lo[a],m.hi[a],m.lo[b],m.hi[b]; m.hi[z]=min(m.hi[z],ha*hb)
        if not rows: return
        if ha==0 or hb==0: m.hi[z]=0.; return
        m.row({z:1.,a:-lb,b:-la},-la*lb,INF); m.row({z:1.,a:-hb,b:-ha},-ha*hb,INF); m.row({z:1.,a:-lb,b:-ha},-INF,-ha*lb); m.row({z:1.,a:-hb,b:-la},-INF,-la*hb)
    for j,l,k in q: mc(q[j,l,k],C[j,k],F[j,l])
    if tracer:
        yu=lambda o,j: 1. if o<N.no else min(N.Co[j,k]/N.L[o-N.no,k] for k in K if N.L[o-N.no,k]>0)
        y={(o,j):m.var(('y',o,j),*g(('y',o,j),0.,yu(o,j)),0.,Y[o,j]) for o in range(S) for j in U}; w={(o,j,l):m.var(('w',o,j,l),0,INF,0.,Y[o,j]*Fl[j,l]) for o in range(S) for j in U for l in D}
        for o,j,l in w: mc(w[o,j,l],y[o,j],F[j,l])
        for j in U:
            m.row({y[o,j]:1. for o in range(N.no)},1,1)
            for l in D:
                d={w[o,j,l]:1. for o in range(N.no)}; d[F[j,l]]=-1.; m.row(d,0,0)
                for k in K: d={w[o,j,l]:B[o,k] for o in range(S) if B[o,k]}; d[q[j,l,k]]=-1.; m.row(d,0,0)
            for k in K: d={y[o,j]:B[o,k] for o in range(S) if B[o,k]}; d[C[j,k]]=-1.; m.row(d,0,0)
            for o in range(S):
                d={w[o,h,j]:1. for h in U}
                for l in D: d[w[o,j,l]]=d.get(w[o,j,l],0.)-1.
                if o<N.no: d[fw[o,j]]=1.
                r=-1. if o==N.no+j else 0.; m.row(d,r,r)
            for t in (12,16,20,25,30,37,45,55,70,85,100,125,160,200,300): d={F[j,l]:1./t for l in D}; d[y[N.no+j,j]]=float(t); m.row(d,2.,INF)      # own load leaves with the outlet: F_j*y_jj>=1
    if tracer and ext:                                                    # throughput T_j with its own range; summed products y*T and C*T; ext>=2: split fractions r=F/T, w=r*(tracer mass)
        T_={}; 
        for j in U:
            lo=sum(m.lo[F[j,l]] for l in D); hi=min(TM[j],sum(m.hi[F[j,l]] for l in D)); lo=max([lo]+[N.L[j,k]/m.hi[C[j,k]] for k in K if N.L[j,k]>0 and np.isfinite(m.hi[C[j,k]]) and m.hi[C[j,k]]>0]); T_[j]=m.var(('T',j),*g(('T',j),lo,hi),0.,Fj[j]); d={F[j,l]:1. for l in D}; d[T_[j]]=-1.; m.row(d,0,0)
            for o in range(S): z=m.var(('W',o,j),0,INF,0.,Y[o,j]*Fj[j]); d={w[o,j,l]:1. for l in D}; d[z]=-1.; m.row(d,0,0); mc(z,y[o,j],T_[j])
            for k in K: z=m.var(('Q',j,k),0,INF,0.,co[j,k]*Fj[j]); d={q[j,l,k]:1. for l in D}; d[z]=-1.; m.row(d,0,0); mc(z,C[j,k],T_[j])
        if ext>=2:
            for j in U:
                r_={}; Tl,Th=m.lo[T_[j]],m.hi[T_[j]]
                for l in D: r_[l]=m.var(('r',j,l),*g(('r',j,l),m.lo[F[j,l]]/Th if Th>0 else 0.,min(1.,m.hi[F[j,l]]/Tl) if Tl>0 else 1.),0.,Fl[j,l]/Fj[j] if Fj[j]>0 else 0.)
                m.row({r_[l]:1. for l in D},1,1)
                for l in D: mc(F[j,l],r_[l],T_[j])
                if ext>=3:
                    for o in range(S):
                        for l in D: mc(w[o,j,l],r_[l],m.n['W',o,j])
    x=np.array(m.x); A=m.mat(); s_=A@x; sc=1+abs(A)@abs(x); a=np.array([r[1] for r in m.R]); b=np.array([r[2] for r in m.R]); m.chk=(float(max(np.max((a-s_)/sc),np.max((s_-b)/sc))),float(max(np.max(np.array(m.lo)-x),np.max(x-np.array(m.hi)))),float(np.dot(m.c,x))); return m
if __name__=='__main__':
    N=Net(sys.argv[1]); print(sys.argv[1],'UB %.6f'%N.UB,'units',N.nu,'contaminants',N.nk,'fresh',N.nf,'sources',N.nq,'demands',N.ns,'limits',len(N.mx),flush=True)
    for a in (False,True):
        t=time.time(); m=build(N,a); h=m.lp(); 
        if len(m.lo)>5000: h.setOptionValue('solver','ipm')
        h.run(); print('tracer',a,'root %.4f'%h.getInfo().objective_function_value,h.modelStatusToString(h.getModelStatus()),'vars %d rows %d'%(len(m.lo),len(m.R)),'%.1fs'%(time.time()-t),'listed point: worst row %.1e outside %.1e value %.4f'%m.chk,flush=True)
