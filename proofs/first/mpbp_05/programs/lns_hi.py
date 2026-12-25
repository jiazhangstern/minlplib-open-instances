"""neighbourhood search with HiGHS: linear restriction in which every tank content is counted with a quality level that is not better than the true one, so every solution is feasible.
levels of a tank: customer limits, pure sources, and the qualities that occur in the present point (so the present point stays feasible).
python work/lns_hi.py NN SECONDS SEED [start=FILE.sol] [drop=V]     better points go to work/sol (checked on the original model by finish())"""
import sys; sys.path[:0]=['work','.']
from cls import *
from mps import totarget
import pol
np.seterr(all='ignore')
import os
def qualm(cm,mg=float(os.environ.get("QMARGIN","2e-6"))):
    """limits with a small margin, so that points of the linear solver keep the true limits"""
    return [(qs,[u-mg if u<max(qs) else u for u in U]) for qs,U in quals(cm)]
def quality(cm,f,z,Q):
    """true qualities of every tank content at the end of t"""
    x,A,g=cm.recover(np.asarray(f,float),z); return [{(b,t):float(np.dot(qs,A[b,t])/A[b,t].sum()) for b in cm.B for t in range(cm.T) if A[b,t].sum()>1e-6} for qs,U in Q]
def snap(w,U,hi):
    for u in U:
        if abs(w-u)<1e-5: return float(u)
    return min(hi,round(w,10))
def levels(cm,f,z,Q,rng=None,extra=0):
    q=quality(cm,f,z,Q); C=[]
    for (qs,U),v in zip(Q,q):
        lo,hi=min(qs),max(qs); K={}
        for b in cm.B:
            L2=sorted({snap(v[k],U,hi) for k in v if k[0]==b})
            L=sorted(set(L2)|{u for u in U if u<hi}|set(qs)|({float(rng.uniform(lo,hi)) for _ in range(extra)} if rng is not None else set()))
            K[b]=[(w,w) for w in L]
        C.append(K)
    return C
def allowed(cm,f,z,Q,C,rng,extra=2):
    """levels allowed at (b,t): those of the present contents around t, and a few random ones per tank"""
    q=quality(cm,f,z,Q); R=[]
    for (qs,U),v,K in zip(Q,q,C):
        A={}; hi=max(qs)
        for b in cm.B:
            L=[w for w,_ in K[b]]; at={t:min(range(len(L)),key=lambda k:abs(L[k]-snap(v[b,t],U,hi))) for t in range(cm.T) if (b,t) in v}; X=set(rng.choice(len(L),min(extra,len(L)),replace=False).tolist()); 
            for t in range(cm.T):
                p=[s for s in at if s<=t][-1:]; n=[s for s in at if s>t][:1]; S={at[s] for s in p+n}|{at[s] for s in (t-1,t+1,t+2) if s in at}|X
                A[b,t]=S or {len(L)-1}
        R.append(A)
    return R
def solve(cm,Q,C,z,free,cut,tl,seed,sh=False,allow=None,pen=0.,ph=False):
    import cls
    cls_cells=cls.cells; cls.cells=lambda cm_,spec:(Q,C)
    try: m=buildc(cm,'/'.join('X' for _ in Q),True,sh,(),{i for i in range(len(z)) if z[i] or i in free or ph and cm.arcs[i][3]>ph},allow,pen,ph=bool(ph))
    finally: cls.cells=cls_cells
    for i in m.keep:
        if i not in free: m.l[m.z[i]]=m.u[m.z[i]]=float(z[i])
    j=[j for j,c in enumerate(m.c) if c]; m.row([(k,m.c[k]) for k in j],cut,inf); h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('time_limit',tl); h.setOptionValue('random_seed',seed); h.setOptionValue('threads',1); h.setOptionValue('mip_rel_gap',1e-4); h.run(); st=h.modelStatusToString(h.getModelStatus())
    q=h.getInfo(); s=h.getSolution()
    if s.value_valid and q.primal_solution_status==2:
        x=np.array(s.col_value); f,zz=design(cm,m,x); return st,q.objective_function_value,f,zz
    return st,None,None,None
def value(cm,f,z): return float(sum(cm.c[i]*f[i]+cm.cb[i]*z[i] for i in range(len(z))))
def excess(cm,f,z,Q):
    """sum over deliveries of amount times quality above the limit"""
    q=quality(cm,f,z,Q); return sum(f[i]*max(0.,v.get((a[1],a[3]-1),0.)-U[cm.Dn.index(a[2])]-1e-6) for (qs,U),v in zip(Q,q) for i,a in enumerate(cm.arcs) if z[i] and a[2] in cm.Dn)
def penal(cm,f,z,tl,seed,rho=30.,up=1.05,verb=True,frac=.3):
    """search from a design whose deliveries break quality limits; the violation costs rho per unit and rho grows; returns a point without violation"""
    t0=time.time(); rng=np.random.default_rng(seed); Q=qualm(cm); it=0
    while time.time()-t0<tl:
        e=excess(cm,f,z,Q)
        if e<1e-7: break
        cur=value(cm,f,z)-rho*e; kind,free=nbh(cm,z,rng,frac); C=levels(cm,f,z,Q,rng,int(rng.integers(0,2))); st,v,f2,z2=solve(cm,Q,C,z,free,cur-1e-3,8.,int(rng.integers(1,10**6)),allow=allowed(cm,f,z,Q,C,rng,int(rng.integers(1,5))),pen=rho); it+=1; g=False
        if v is not None:
            e2=excess(cm,f2,z2,Q); w=value(cm,f2,z2)-rho*e2; g=w>cur+.01
            if w>=cur-1e-6: f,z=f2,z2
            if g and verb and rng.random()<.3: print('  %.0fs'%(time.time()-t0),'rho %.0f'%rho,kind,'value %.3f'%value(cm,f,z),'excess %.4f'%e2,'transfers',sum(z),flush=True)
        if not g: rho*=up
        frac=max(.08,frac*.93) if st=='Time limit reached' else min(1.,frac*1.02)
    return f,z,excess(cm,f,z,Q)
def lift(w,t,U,hi,T):
    """quality level used in lp_levels: a little above the true quality, more for later periods, so that a point with rounding errors stays feasible; never above a limit it respects"""
    for u in sorted(U):
        if w<=u+1e-5: return float(min(u,w+1.5e-6*(t+1)/T,hi))
    return min(hi,w+1.5e-6*(t+1)/T)
def lp_levels(cm,f,z,Q,mg):
    """linear program for a fixed design: every tank content counted with the quality it has now (never better than the true one); flows free"""
    m=H(); D,P,T=cm.D,cm.P,cm.T; on=[i for i in range(len(z)) if z[i]]; fv={i:m.var(cm.arcs[i][5],cm.arcs[i][6],cm.c[i]) for i in on}; q=quality(cm,f,z,Q); IN={};OUT={}
    for i in on: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    for s in cm.S:
        for t in range(T):
            if D.sup[s,t]>0: m.row([(fv[i],1) for i in OUT.get((s,t),[])],D.sup[s,t],D.sup[s,t])
    for d in cm.Dn:
        for t in range(T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=IN.get((d,t),[]); 
            if L or P.lb[j]>0: m.row([(fv[i],1) for i in L],P.lb[j],P.ub[j])
    def lev(v,b,t,qs,U):      # a content that is empty now has the quality of the last content (it could keep a rest in the new solution)
        while t>=0 and (b,t) not in v and not IN.get((b,t)): t-=1
        return max(qs) if t<0 or (b,t) not in v else lift(v[b,t],t,U,max(qs),T)
    for b in cm.B:
        I=[m.var(0,cm.cap[b,t]) for t in range(T)]
        for t in range(T):
            In=IN.get((b,t),[]); Out=OUT.get((b,t),[]); m.row([(I[t],1)]+([(I[t-1],-1)] if t else [])+[(fv[i],-1) for i in In]+[(fv[i],1) for i in Out],0,0)
            for (qs,U),v in zip(Q,q):
                w=lambda b_,t_,qs=qs,U=U,v=v:lev(v,b_,t_,qs,U)
                if In: m.row([(I[t],w(b,t))]+([(I[t-1],-w(b,t-1))] if t else [])+[(fv[i],-(qs[cm.S.index(cm.arcs[i][1])] if cm.arcs[i][1] in cm.S else w(cm.arcs[i][1],t-1))) for i in In],0,inf)
                for i in Out:
                    if cm.arcs[i][2] in cm.Dn and w(b,t-1)>U[cm.Dn.index(cm.arcs[i][2])]+1e-9: return None
    # a tank that is empty before a filling has no old quality to respect: its content is 0, so the row above is right in any case
    h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('primal_feasibility_tolerance',1e-9); h.setOptionValue('dual_feasibility_tolerance',1e-9); h.run()
    if h.modelStatusToString(h.getModelStatus())!='Optimal': return None
    x=np.array(h.getSolution().col_value); g=np.zeros(len(z))
    for i in on: g[i]=x[fv[i]]
    return g
def polish(cm,f,z,it=30):
    """best (value,violation,x) for a fixed design, checked on the original model"""
    import pol as pl
    Q=quals(cm); z=[int(v>.5) for v in z]; f=np.where(np.array(z)>0,f,0.); best=None; bad=0
    for k in range(it):
        g=lp_levels(cm,f,z,Q,0)
        if g is None: break
        f=g; x=totarget(cm,f,z); o,v=objective(cm.P,x),violation(cm.P,x); up=v<=1e-9 and (best is None or o>best[0]+1e-6)
        if up: best=(o,v,x)
        bad=0 if up else bad+1
        if bad>=2: break
    try:
        b=pl.refine(cm,np.array(f,float) if best is None else np.array([best[2][a[0]] for a in cm.arcs]),z)
        if b and b[1]<=1e-9 and (best is None or b[0]>best[0]): best=b
    except Exception: pass
    return best
def nbh(cm,z,rng,frac):
    B=list(cm.B); T=cm.T; kind=rng.choice(['win','tank','any','tw','winb']); fr=frac*float(rng.uniform(.6,1.4))
    if kind=='win': w=max(1,min(T,round(fr*T+.3))); s=rng.integers(0,T-w+1); fn=lambda a:s<=a[3]<s+w
    elif kind=='tank': k=max(2,round(min(.95,1.6*fr)*len(B))); S=set(rng.choice(B,min(k,len(B)),replace=False).tolist()); fn=lambda a:all(v in S for v in (a[1],a[2]) if v in cm.B)
    elif kind=='any': k=max(1,round(.6*fr*len(B))); S=set(rng.choice(B,min(k,len(B)),replace=False).tolist()); fn=lambda a:any(v in S for v in (a[1],a[2]))
    elif kind=='tw': w=max(2,min(T,round(1.8*fr*T))); s=rng.integers(0,T-w+1); k=max(2,round(min(.95,1.8*fr)*len(B))); S=set(rng.choice(B,min(k,len(B)),replace=False).tolist()); fn=lambda a:s<=a[3]<s+w and all(v in S for v in (a[1],a[2]) if v in cm.B)
    else:      # window moving with the layers
        La=layers(cm); w=max(1,min(T,round(fr*T+.3))); s=rng.integers(0,T-w+1); lay=lambda a:0 if a[1] in cm.S else 1+La[a[1]]; fn=lambda a:s<=a[3]-lay(a)<s+w
    return kind,{i for i,a in enumerate(cm.arcs) if fn(a)}
def loop(cm,f,z,tl,seed,tls=12.,verb=True,frac=.35,store=True,goal=1e99,drop=0.):
    """improves a true point; returns the best (value,f,z)"""
    t0=time.time(); rng=np.random.default_rng(seed); Q=qualm(cm); cur=value(cm,f,z); best=(cur,np.array(f),list(z)); stat={}; it=0; last=time.time(); stored=float(open('work/sol/%s.sol'%cm.P.name).readline().split()[1]) if store else 1e99
    if store and cur>stored+1e-6: stored=max(stored,finish(cm,np.array(f),z,None,stored,'lns_hi start'))
    while time.time()-t0<tl and best[0]<goal:
        kind,free=nbh(cm,z,rng,frac); C=levels(cm,f,z,Q,rng,int(rng.integers(0,3))); d=drop*cur*float(rng.random())**2 if drop else 0.; st,v,f2,z2=solve(cm,Q,C,z,free,cur-d+.02,min(tls,max(1.,tl-time.time()+t0)),int(rng.integers(1,10**6)),allow=allowed(cm,f,z,Q,C,rng,int(rng.integers(0,4)))); it+=1; s=stat.setdefault(kind,[0,0,0]); s[0]+=1; s[1]+=st=='Time limit reached'; ok=False
        if v is not None and z2!=list(z):
            p=polish(cm,f2,z2)
            if p:
                x=p[2]; f2=np.array([x[a[0]] for a in cm.arcs]); z2=[round(x[a[4]]) for a in cm.arcs]; v2=p[0]
                if v2>cur-d: ok=v2>cur+1e-6; cur,f,z=v2,f2,z2
                if v2>best[0]+1e-6:
                    best=(v2,f2.copy(),list(z2)); s[2]+=1; last=time.time()
                    if verb: print('%.0fs'%(time.time()-t0),kind,len(free),'best %.4f'%v2,'transfers',sum(z2),flush=True)
                    if store and v2>stored+1e-6: stored=max(stored,finish(cm,f2,z2,None,stored,'lns_hi'))
        frac=max(.08,frac*.93) if st=='Time limit reached' and not ok else min(1.2,frac*1.04) if not ok else frac
    if verb: print('LNS_HI',cm.P.name,'seed',seed,'best %.4f'%best[0],'iterations',it,'frac %.2f'%frac,stat,flush=True)
    return best
def loadsol(cm,fn): d_={l.split()[0]:float(l.split()[1]) for l in open(fn)}; return np.array([d_.get(cm.P.vn[a[0]],0.) for a in cm.arcs]),[1 if d_.get(cm.P.vn[a[4]],0.)>.5 else 0 for a in cm.arcs]
if __name__=='__main__':
    n,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); o=dict(q.split('=') for q in sys.argv[4:]); cm=CM('mpbp_'+n); f,z=loadsol(cm,o.get('start','work/sol/mpbp_%s.sol'%n)); print('start %.4f'%value(cm,f,z),flush=True); loop(cm,f,z,tl,seed,drop=float(o.get('drop','0')))
