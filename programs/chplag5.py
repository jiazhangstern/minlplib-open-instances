"""chp_shorttermplan2d: Lagrangian by unit. Rows of the valid MILP relaxation (chp2/chp3 cuts); hourly heat and cooling rows are priced; every unit is a small MILP. args: iterations procs"""
import sys; av=sys.argv[:]; sys.argv=['x','1','1','1','1']
from chp2 import *; import multiprocessing as mp
inf=highspy.kHighsInf; f=lambda v:max(min(v,inf),-inf); US=None
def rows():
    cuts=pickle.load(open(__import__('os').environ.get('CUTS','runs/chp3_cuts.pkl'),'rb')); R=[]
    for k in range(P.m):
        if k in NL: continue
        l={j:c for j,c in J(k).items() if c}
        if l: R.append((f(P.cl[k]),f(P.cu[k]),l,0))
    for t in range(T):
        u=Unit([v for v in U if v[0]==(6,)][0],t); L,H=u.box[0]; R+=[(-inf,0.,{6*T+t:1.,22*T+t:-H},1),(0.,inf,{6*T+t:1.,22*T+t:-L},1)]
    R+=[(-inf,0.,c,2) for c in cuts]; return R
def split(R):
    link=[];par=list(range(P.n))
    def fd(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    rest=[]
    for r in R:
        b={j//T for j in r[2]}
        if 64 in b: continue
        if (52 in b and ({34,45}&b)) or (25 in b and 26 in b): link.append(r); continue
        rest.append(r); q=list(r[2]); [par.__setitem__(fd(a),fd(q[0])) for a in q[1:]]
    comp=collections.defaultdict(list); [comp[fd(j)].append(j) for j in range(P.n)]; rc=collections.defaultdict(list); [rc[fd(next(iter(r[2])))].append(r) for r in rest]
    return link,[(sorted(v),rc[k]) for k,v in comp.items()]
if __name__=='__main__' or True:
    pass
G=np.zeros(P.n); [G.__setitem__(j,c) for j,c in dict(P.g).items()]; ISet=set(I); HS={}
for k in range(P.m):   # hourly cost = combination of the other blocks
    l={j:c for j,c in J(k).items() if c}
    if k not in NL and any(j//T==64 for j in l): q=[j for j in l if j//T==64][0]; assert P.cl[k]==P.cu[k]==0; g=G[q]; [G.__setitem__(j,G[j]-g*c/l[q]) for j,c in l.items()]; assert abs(G[q])<1e-12
def sub(a):
    i,cost,gap=a; cols,rw=COMP[i]
    if i not in HS:
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); n=len(cols); pos={j:q for q,j in enumerate(cols)}; h.addVars(n,np.array([f(P.lb[j]) for j in cols]),np.array([f(P.ub[j]) for j in cols])); st=[0];ix=[];va=[]
        for l,u,d_,_ in rw: ix+=[pos[j] for j in d_]; va+=list(d_.values()); st.append(len(ix))
        h.addRows(len(rw),np.array([r[0] for r in rw],float),np.array([r[1] for r in rw],float),len(ix),np.array(st[:-1],dtype=np.int32),np.array(ix,dtype=np.int32),np.array(va,float)); [h.changeColIntegrality(pos[j],highspy.HighsVarType.kInteger) for j in cols if j in ISet]; HS[i]=h
    h=HS[i]; n=len(cols); h.setOptionValue('mip_rel_gap',gap); h.setOptionValue('mip_abs_gap',.01); h.setOptionValue('time_limit',h.getRunTime()+60.); h.changeColsCost(n,np.arange(n,dtype=np.int32),cost); h.run(); inf_=h.getInfo(); x=np.array(h.getSolution().col_value); mi=any(j in ISet for j in cols)
    assert len(x)==n,(i,h.getModelStatus()); return i,(inf_.mip_dual_bound if mi else inf_.objective_function_value),x
if __name__=='__main__':
    ITn,np_=int(av[1]),int(av[2]); t0=time.time(); R=rows(); link,COMP=split(R); print('linking rows',len(link),'components',[(len(c[0]),len(c[1]),sum(j in ISet for j in c[0])) for c in COMP if len(c[0])>1],flush=True); COMP=[c for c in COMP if c[1] or any(G[j] for j in c[0]) or any(j in r[2] for r in link for j in c[0])]
    # LP relaxation for starting prices
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.addVars(P.n,np.array([f(v) for v in P.lb]),np.array([f(v) for v in P.ub])); h.changeColsCost(P.n,np.arange(P.n,dtype=np.int32),G)
    A=link+[r for r in R if r not in link] if False else link+[r for c in COMP for r in c[1]]; st=[0];ix=[];va=[]
    for l,u,d_,_ in A: ix+=list(d_); va+=list(d_.values()); st.append(len(ix))
    h.addRows(len(A),np.array([r[0] for r in A]),np.array([r[1] for r in A]),len(ix),np.array(st[:-1],dtype=np.int32),np.array(ix,dtype=np.int32),np.array(va,float)); h.run(); print('LP relaxation %.4f'%h.getInfo().objective_function_value,'%.0fs'%(time.time()-t0),flush=True); lam=np.array(h.getSolution().row_dual)[:len(link)]; eq=np.array([r[0]==r[1] for r in link]); lam=np.where(eq,lam,np.maximum(lam,0)); lam=LAM0 if (LAM0:=(np.load('runs/chp5_lam0.npy') if __import__('os').path.exists('runs/chp5_lam0.npy') else None)) is not None else lam
    from scipy.sparse import csr_matrix; Lk=csr_matrix(([c for r in link for c in r[2].values()],([i for i,r in enumerate(link) for _ in r[2]],[j for r in link for j in r[2]])),shape=(len(link),P.n)); b=np.array([r[0] for r in link]); assert all(r[1]>=1e20 or r[0]==r[1] for r in link)
    m=len(link); nc=len(COMP); best=-np.inf; bl=lam.copy(); D=max(abs(lam).max()*.1,1.); mas=highspy.Highs(); mas.setOptionValue('output_flag',False); mas.setOptionValue('threads',1); mas.addVars(m+nc,np.full(m+nc,-inf),np.full(m+nc,inf)); mas.changeColsBounds(nc,np.arange(m,m+nc,dtype=np.int32),np.full(nc,-1e8),np.full(nc,1e8)); mas.changeColsCost(m+nc,np.arange(m+nc,dtype=np.int32),np.concatenate([b,np.ones(nc)])); mas.changeObjectiveSense(highspy.ObjSense.kMaximize)
    with mp.get_context('fork').Pool(np_) as po:
        for it in range(ITn):
            red=G-Lk.T@lam; rs=po.map(sub,[(i,red[COMP[i][0]],1e-6) for i in range(nc)],chunksize=1); val=lam@b+sum(r[1] for r in rs)
            for i,dv,x in rs:
                cols=COMP[i][0]; g=Lk[:,cols]@x; c0=G[cols]@x; nz=np.nonzero(np.abs(g)>1e-12)[0]; mas.addRow(-inf,c0,len(nz)+1,np.append(nz,m+i).astype(np.int32),np.append(g[nz],1.))
            pred=None
            if val>best: 
                if it: D=min(D*1.5,1e4)
                best=val; bl=lam.copy(); np.save('runs/chplag5_lam.npy',bl)
            else: D*=.6
            mas.changeColsBounds(m,np.arange(m,dtype=np.int32),np.where(eq,bl-D,np.maximum(bl-D,0)),bl+D); mas.run(); s=np.array(mas.getSolution().col_value); up=mas.getInfo().objective_function_value; lam=s[:m]
            if it%5==0 or it==ITn-1: print(it,'value %.3f'%val,'best %.4f'%best,'model %.3f'%up,'radius %.3g'%D,'%.0fs'%(time.time()-t0),flush=True)
            if up-best<.5: print('converged'); break
    print('RESULT Lagrangian bound %.4f'%best,'live 478663.7834 listed',UB,'gap %.3e'%((UB-best)/UB))
