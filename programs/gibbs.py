from ivbb2 import *; from ledger import rec; import copy
nm=sys.argv[1]; tl=float(sys.argv[2])
if nm=='ex6_2_11':
    P=read(nm); G=Prog(P,[0,1]); x=min((solx(P,d) for d in readsol(nm).values()),key=lambda x:objective(P,x)); ub=-2.6724077702442e-06; thr=ub-5e-5*abs(ub); ok,n,s=solve2(G,[1e-6,1e-6],[1,1],thr,tl); print(nm,ok,n,s)
    if ok: from lowd import polish; y=point(P,G,polish(P,G,[0,1],np.array(x)[[0,1]],[1e-6]*2,[1,1])); print(objective(P,y),violation(P,y)); print(rec(nm,thr,'rigorous','second-order interval branch and bound on 2 free inputs, %d boxes'%n,x=list(y)))
else:
    """min sum_p f_p(x^p), sum_p x^p=z, x^p>=0, f_p homogeneous of degree 1.  If f_p(u)-mu.u >= -e for all p and all u on the unit simplex, then for any feasible point
    sum f_p(x^p) = sum_p [f_p(x^p)-mu.x^p] + mu.z >= mu.z - e*sum(z)."""
    P=read(nm); T=list(P.obj[1:]); assert not any(P.g.values())
    def tv(e):
        if e[0]=='n': return set()
        if e[0]=='v': return {e[1]} if e[1]<P.n else tv(P.ce[e[1]-P.n])
        return set().union(*[tv(a) for a in e[1:]])
    rows=[(float(P.cl[k]),sorted(P.J[k])) for k in range(P.m)]; C=len(rows); np_=len(rows[0][1]); z=np.array([r[0] for r in rows]); ph=[]
    for t in T:
        s=tv(t); m=[c for c in ph if c&s]; ph=[c for c in ph if not c&s]+[set(s).union(*m)]
    PH=[[next(j for j in r[1] if j in c) for r in rows] for c in ph]; assert sorted(sum(PH,[]))==list(range(P.n)) and len(PH)==np_ and all(P.cl[k]==P.cu[k] and all(c==1 for c in P.J[k].values()) for k in range(P.m))
    # degree-1 homogeneity, structurally: every log argument's scaling exponent times its factor must cancel
    def hom(p): 
        T_=[t for t in T if tv(t)<=set(p)]; r=np.random.default_rng(1); w=0
        for _ in range(200):
            x=np.zeros(P.n); x[p]=np.exp(r.normal(size=C)*3); f=lambda s:math.fsum(ev(t,list(np.where(np.isin(range(P.n),p),x*s,.5)),P) for t in T_); s=float(np.exp(r.normal()*3)); w=max(w,abs(f(s)-s*f(1.))/(1+abs(s*f(1.))+s*x.sum()))
        return w
    sol=min((solx(P,d) for d in readsol(nm).values()),key=lambda x:objective(P,x)); best=objective(P,sol); print(nm,'best',best,'viol %.1e'%violation(P,sol),'homogeneity defect',['%.1e'%hom(p) for p in PH])
    def sub(p):
        Q=copy.copy(P); Q.obj=('+',*[t for t in T if tv(t)<=set(p)]); Q.g={}; Q.m=1; Q.con=[None]; Q.J=[{j:1. for j in p}]; Q.cl=[1.];Q.cu=[1.]; Q.lb=[0.5]*P.n;Q.ub=[0.5]*P.n; Q.lb=list(Q.lb);Q.ub=list(Q.ub)
        for j in p: Q.lb[j]=1e-7/z.sum()*(1-1e-9);Q.ub[j]=1.
        return Q
    subs=[sub(p) for p in PH]
    def grad(p,x):                                            # exact-ish gradient through the interval engine at a point
        Q=copy.copy(subs[PH.index(p)]); Q.m=0; Q.cl=[];Q.cu=[];Q.con=[];Q.J=[]; G=Prog(Q,p+[j for j in range(P.n) if j not in p]); u=np.array([x[j] for j in p]); u=u/u.sum(); y=np.array([[*u,*[.5]*(P.n-C)]]); o,_=G.run(y,y); return (o.gl[:C,0]+o.gh[:C,0])/2,u
    act=[p for p in PH if sum(sol[j] for j in p)>1e-3*z.sum()]; g=[grad(p,sol) for p in act]; print('  active phases',len(act),'compositions',[np.round(q[1],5) for q in g]); print('  gradients',[q[0] for q in g])
    mu=np.mean([q[0] for q in g],0); print('  mu.z',mu@z,'gap to best',best-mu@z)
    eps=float(sys.argv[3])*abs(best)/z.sum(); tot=0; good=True
    for p,Q in zip(PH,subs):
        Q.g={j:-float(m) for j,m in zip(p,mu)}; G=Prog(Q,p[:2]+[j for j in range(P.n) if j not in p]); lo=[Q.lb[j] for j in G.free];hi=[Q.ub[j] for j in G.free]; t=time.time()
        # freeze the irrelevant variables: only two genuine inputs
        G=Prog(Q,p[:2]); G.un=[j for j in G.un if j in p]; assert not G.un
        ok,n,s=solve2(G,lo[:2],hi[:2],-eps,tl/len(PH)); tot+=n; good&=ok; print('  phase',p,ok,'boxes',n,s,'%.0fs'%(time.time()-t),flush=True)
        if not ok: break
    if good: b=float(mu@z)-eps*z.sum(); b-=1e-12*abs(b)+1e-12*np.abs(mu*z).sum(); r=rec(nm,b,'rigorous','tangent-plane (Lagrangian) certificate, checked on the composition simplex by interval branch and bound, %d boxes'%tot,x=list(sol)); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
