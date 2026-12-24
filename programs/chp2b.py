"""chp2.py seconds_mip threads [rounds]: chp_shorttermplan2d. Every unit-hour {(inputs, outputs): out<=f(in)} * on is replaced by its convex hull through support-function cuts
   lam.out + mu.in <= z(lam,mu)*on,  lam>=0,  z = max over the operating range of lam.f(in)+mu.in (grid value plus a curvature/slope error term, so valid).  All linear rows and integrality are kept; MILP bound."""
import sys,time,pickle,collections,math; from wno import *; import highspy
nm='chp_shorttermplan2d'; P=read(nm); T=48; J=lambda k:(P.J[k] if isinstance(P.J[k],dict) else dict(P.J[k])); nl=[k for k in range(P.m) if P.con[k] and P.con[k][0]!='n']; NL=set(nl); I=sorted(P.int); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else 9e9),float); UB=objective(P,X)
U=[((0,),18,(34,),None),((1,),19,(35,),None),((2,),20,(36,),None),((3,),21,(37,),None),((4,),16,(27,38),None),((5,),17,(28,39),None),((6,),22,(31,42),13),((7,),14,(29,40),None),((8,),15,(30,41),None),((9,11),23,(32,43),None),((10,12),24,(33,44),None)]
row={}
for k in nl:
    vs=set(rowvars(P,k))|{j for j,c in J(k).items() if c}; row.setdefault((tuple(sorted({j//T for j in vs})),min(vs)%T),[]).append(k)
def f_of(k,out,on):
    """row  c*out + p(in)*on <= 0  ->  out <= -p(in)/c as {monomial in blocks: coef}"""
    p=full_poly(P,k); c=0; q={}
    for t,v in p.items():
        if not v: continue
        b=tuple(j//T for j in t)
        if b==(out,): c=v
        else:
            b=list(b); assert on in b,(k,b); b.remove(on); q[tuple(sorted(b))]=q.get(tuple(sorted(b)),0)-v
    assert c>0 and P.cu[k]==0; return {m:v/c for m,v in q.items()}
lims=collections.defaultdict(lambda:[None,None]) if 'collections' in globals() else None
def limits(x,on,t):                                      # L*on<=x<=U*on from two-variable rows
    a,b=x*T+t,on*T+t; L=0.;H=P.ub[a]
    for k in range(P.m):
        if k in NL: continue
        l={j:c for j,c in J(k).items() if c}
        if set(l)=={a,b} and P.cu[k]==0:
            if l[a]<0: L=max(L,l[b]/-l[a])
            else: H=min(H,-l[b]/l[a])
    return L,H
two={}
for k in range(P.m):
    if k in NL: continue
    l={j:c for j,c in J(k).items() if c}
    if len(l)==2 and P.cu[k]==0 and P.cl[k]==-math.inf: two.setdefault(frozenset(l),[]).append(l)
def limits(x,on,t):
    a,b=x*T+t,on*T+t; L=0.;H=float(P.ub[a])
    for l in two.get(frozenset((a,b)),[]):
        if l[a]<0: L=max(L,l[b]/-l[a])
        else: H=min(H,-l[b]/l[a])
    return L,H
ev=lambda p,V:sum(c*np.prod([V[b] for b in m],axis=0) if m else c for m,c in p.items())
def d(p,b): q={}; [q.__setitem__(tuple(sorted(list(m[:m.index(b)])+list(m[m.index(b)+1:]))),q.get(tuple(sorted(list(m[:m.index(b)])+list(m[m.index(b)+1:]))),0)+c*m.count(b)) for m,c in p.items() if b in m]; return q
OV={}
class Unit:
    th=1; skipped=0
    def __init__(s,u,t):
        s.x,s.on,s.out,aux=u; s.t=t; s.f=[]
        for o in s.out:
            key=tuple(sorted({*s.x[:1],s.on,o}|({aux} if aux else set())|({s.x[1]} if len(s.x)>1 and o>=43 else set()))); ks=[k for k in row[key,t] if P.cu[k]==0]; assert len(ks)==1,(key,ks); s.f.append(f_of(ks[0],o,s.on))
        if aux:
            pr=[full_poly(P,k) for k in row[(s.x[0],aux,s.on),t]]; g=np.linspace(P.lb[aux*T+t],P.ub[aux*T+t],41); lo=[];hi=[]
            for p in pr:
                c=p[(s.x[0]*T+t,)]; q={tuple(j//T for j in m if j//T!=s.on):v for m,v in p.items() if v and m!=(s.x[0]*T+t,)}; w=-ev(q,{aux:g})/c; (hi if c>0 else lo).append(w)
            s.box=[(min(map(min,lo))-1e-3,max(map(max,hi))+1e-3),(float(P.lb[aux*T+t]),float(P.ub[aux*T+t]))]; s.dim=(s.x[0],aux); s.reg=None
        elif len(s.x)==2:
            s.box=[limits(s.x[0],s.on,t),(0.,float(P.ub[s.x[1]*T+t]))]; s.dim=s.x; k=row[(s.x[0],s.x[1]),t][0]; s.reg=({tuple(sorted(j//T for j in m)):v for m,v in full_poly(P,k).items() if v},P.cu[k])
        else: s.box=[limits(s.x[0],s.on,t)]; s.dim=s.x; s.reg=None
        s.box=OV.get((s.on,t),s.box)
        n=(4001,) if len(s.dim)==1 else ((401,81) if aux else (401,401)); ax=[np.linspace(a,b,k) for (a,b),k in zip(s.box,n)]; s.h=[(b-a)/(k-1)/2 for (a,b),k in zip(s.box,n)]; G=np.meshgrid(*ax,indexing='ij'); V={b:g.ravel() for b,g in zip(s.dim,G)}
        if s.reg:                                      # keep cells that may touch the allowed region
            g=ev(s.reg[0],V)-s.reg[1]; sl=sum(np.abs(ev(d(s.reg[0],b),V))*h for b,h in zip(s.dim,s.h))+sum(abs(c) for m,c in s.reg[0].items() if len(m)==2)*max(s.h)**2; keep=g<=sl; V={b:v[keep] for b,v in V.items()}; s.edge=(g+sl>0)[keep]; s.true=(g<=1e-9)[keep]
        else: s.edge=np.zeros(len(V[s.dim[0]]),bool); s.true=~s.edge
        s.IN=np.array([V[b] for b in s.x]); s.F=np.array([ev(p,V)*np.ones(len(V[s.dim[0]])) for p in s.f])
        s.sl=np.array([sum(np.abs(ev(d(p,b),V))*np.ones(len(V[s.dim[0]]))*h for b,h in zip(s.dim,s.h)) for p in s.f])     # first-order change inside a half cell
        s.cu=np.array([.5*sum(np.abs(ev(d(d(p,a),b),V)*np.ones(len(V[s.dim[0]]))).max()*ha*hb for a,ha in zip(s.dim,s.h) for b,hb in zip(s.dim,s.h)) for p in s.f])*1.05
        s.sc=np.maximum(np.abs(s.F).max(1),1e-9); s.si=np.array([max(abs(b),1e-9) for (a,b) in s.box[:len(s.x)]]); q=np.nonzero(s.true)[0]; s.smp=q[np.unique(np.linspace(0,len(q)-1,900).astype(int))] if len(s.dim)>1 else q[::20]
        if s.reg or aux:                               # add the boundary points of the sample cloud
            C=np.vstack([s.IN,s.F])[:,q]; rng=np.random.default_rng(0); W=rng.normal(size=(300,len(C))); W[:,len(s.x):]=np.abs(W[:,len(s.x):]); W/=np.abs(C).max(1)+1e-9; s.smp=np.unique(np.concatenate([s.smp[::3],q[np.argmax(W@C,axis=1)]]))
    def z(s,lam,mu):
        v=lam@s.F+mu@s.IN; e=lam@s.cu+np.zeros(len(v)); ed=s.edge
        if ed.any(): e=e+np.where(ed,lam@s.sl+np.abs(mu)@np.array(s.h[:len(s.x)]),0.)   # cells on the region border: first-order slack
        return float((v+e).max())+1e-9*float(np.abs(v).max())
    def sep(s,xv):
        """most violated support cut at the current point"""
        j=[b*T+s.t for b in (*s.x,s.on,*s.out)]; w=xv[j]; on=w[len(s.x)]; 
        if max(np.abs(w).max(),0)<1e-9: return None
        xi=w[:len(s.x)]; o=w[len(s.x)+1:]; S=np.vstack([s.IN[:,s.smp]/s.si[:,None],s.F[:,s.smp]/s.sc[:,None]]); p=np.concatenate([xi/s.si,o/s.sc]); m=len(p); ni=len(s.x)
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',Unit.th); c=np.concatenate([p,[-on]]); lb_=np.array([-1.]*ni+[0.]*(m-ni)+[-1e3]); ub_=np.array([1.]*m+[1e3])
        if ni==2: ub_[1]=0.
        n=m+1; A=np.hstack([S.T,-np.ones((S.shape[1],1))]); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=len(A); lp.col_cost_=-c; lp.col_lower_=lb_; lp.col_upper_=ub_; lp.row_lower_=np.full(len(A),-1e30); lp.row_upper_=np.zeros(len(A)); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=np.arange(0,n*len(A)+1,n); lp.a_matrix_.index_=np.tile(np.arange(n),len(A)); lp.a_matrix_.value_=A.ravel(); h.passModel(lp); h.run()
        if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: h.clearSolver(); h.setOptionValue('presolve','off'); h.setOptionValue('simplex_strategy',4); h.run()
        if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: Unit.skipped=getattr(Unit,'skipped',0)+1; return None          # no cut, still valid
        y=np.array(h.getSolution().col_value)
        mu=y[:ni]/s.si; lam=np.maximum(y[ni:m],0)/s.sc
        if ni==2: mu[1]=min(mu[1],0.)
        z=s.z(lam,mu); viol=lam@o+mu@xi-z*on
        return (viol,{**{b*T+s.t:float(v) for b,v in zip(s.x,mu)},**{b*T+s.t:float(v) for b,v in zip(s.out,lam)},s.on*T+s.t:-z}) if viol>1e-7 else None
if __name__=='__main__':
    TL,th=float(sys.argv[1]),int(sys.argv[2]); RD=int(sys.argv[3]) if len(sys.argv)>3 else 25; t0=time.time(); US=[Unit(u,t) for u in U for t in range(T)]; print('units',len(US),'%.0fs'%(time.time()-t0),'listed',UB,flush=True)
    # soundness: true operating points (random inputs, outputs at their curves) and the listed point must satisfy every cut
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); inf=highspy.kHighsInf; f=lambda v:max(min(v,inf),-inf); g=np.zeros(P.n); [g.__setitem__(j,c) for j,c in dict(P.g).items()]; h.addVars(P.n,np.array([f(v) for v in P.lb]),np.array([f(v) for v in P.ub])); h.changeColsCost(P.n,np.arange(P.n,dtype=np.int32),g); assert P.sense=='min'
    add=lambda d_,a,b:h.addRow(f(a),f(b),len(d_),np.array(list(d_),dtype=np.int32),np.array(list(d_.values()),float))
    for k in range(P.m):
        if k in NL: continue
        l={j:c for j,c in J(k).items() if c}
        if l: add(l,P.cl[k],P.cu[k])
    aux13=[(6*T+t,22*T+t,Unit(U[6],t).box[0]) for t in range(T)]
    for a,b,(L,H) in aux13: add({a:1.,b:-H},-inf,0.); add({a:1.,b:-L},0.,inf)
    cuts=[]
    for rd in range(RD):
        h.run(); x=np.array(h.getSolution().col_value); v=h.getInfo().objective_function_value; new=[c for c in (u.sep(x) for u in US) if c]; new.sort(key=lambda c:-c[0]); [add(c[1],-inf,0.) for c in new]; cuts+=[c[1] for c in new]; print('round',rd,'LP %.4f'%v,'gap %.3e'%((UB-v)/UB),'cuts',len(new),'worst %.2e'%(new[0][0] if new else 0),'at the listed point worst %.2e'%max([sum(a*X[j] for j,a in c[1].items()) for c in new] or [0]),'%.0fs'%(time.time()-t0),flush=True)
        if not new or new[0][0]<1e-6: break
    pickle.dump(cuts,open('runs/chp2_cuts.pkl','wb')); rng=np.random.default_rng(0); by={}; [by.setdefault(max(c)%T,[]).append(c) for c in cuts]; bad=0; cnt=0
    for u in US:
        V={b:rng.uniform(lo,hi,300) for b,(lo,hi) in zip(u.dim,u.box)}; ok=ev(u.reg[0],V)<=u.reg[1] if u.reg else np.ones(300,bool); O=[ev(p,V)*np.ones(300) for p in u.f]; val={b*T+u.t:V[b] for b in u.x}; val.update({b*T+u.t:o for b,o in zip(u.out,O)}); val[u.on*T+u.t]=np.ones(300)
        for c in by.get(u.t,[]):
            if set(c)<=set(val): w=sum(a*val[j] for j,a in c.items()); cnt+=ok.sum(); bad+=int(((w>1e-7*(1+abs(c[u.on*T+u.t])))&ok).sum())
    print('cut check on',cnt,'random operating points: violations',bad,flush=True)
    assert cnt>0 and len(cuts)>200,'no cuts generated'
    if TL>0:
        highspy.Highs.resetGlobalScheduler(True); h.setOptionValue('threads',th)
        [h.changeColIntegrality(j,highspy.HighsVarType.kInteger) for j in I]; h.setOptionValue('time_limit',TL); h.setOptionValue('mip_rel_gap',2e-5); h.setOptionValue('output_flag',True); h.setOptionValue('mip_min_logging_interval',60.); h.run(); i=h.getInfo(); print('RESULT',nm,h.modelStatusToString(h.getModelStatus()),'bound %.4f best relaxed %.4f'%(i.mip_dual_bound,i.objective_function_value),'listed',UB,'gap %.3e'%((UB-i.mip_dual_bound)/UB),'%.0fs'%(time.time()-t0),flush=True); np.save('runs/chp2_x.npy',np.array(h.getSolution().col_value))
