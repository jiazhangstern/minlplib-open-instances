# recorded: csched2, csched2a
cd . && cat > csched.py <<'EOF'
"""csched2/csched2a: maximise N/T, N=sum_i [A n(1-exp(-b t/n)) + c t - d n] (jointly concave in (t,n): perspective), T>0, mixed-integer linear constraints.
Bound: ratio <= lam  iff  max N - lam T <= 0 (T>0). Outer approximation with tangent planes, MILP by HiGHS."""
import sys,time,numpy as np,highspy; from nl import *; from ledger import rec
nm,TL,th=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); P=read(nm); nlr=[k for k in range(P.m) if P.con[k] and P.con[k][0]!='n']; Tm={}
def par(e,s=1.):                                     # collect N as A,b per (t,n) and linear coefs
    o=e[0]
    if o=='+': [par(b,s) for b in e[1:]]
    elif o=='neg': par(e[1],-s)
    elif o=='*' and len(e)==3 and e[1][0]=='n' and e[2][0]=='v': lin[e[2][1]]=lin.get(e[2][1],0)+s*float(e[1][1])
    elif o=='*' and len(e)==3 and e[2][0]=='v' and e[1][0]=='+': brk(e[1],e[2][1],s)
    else: raise ValueError(str(e)[:300])
def brk(e,n,s):                                       # (A - A exp(-(b t)/n)) * n
    c=0;a=None
    for t in e[1:]:
        if t[0]=='n': c+=float(t[1]); continue
        co=float(t[1][1]); q=t[2]
        if q[0]=='neg': co=-co; q=q[1]
        assert q[0]=='exp' and q[1][0]=='neg' and q[1][1][0]=='/' and q[1][1][2]==('v',n) and q[1][1][1][0]=='*'; b=float(q[1][1][1][1][1]); tv=q[1][1][1][2][1]; assert a is None; a=co
    assert abs(a+c)<1e-6*abs(c) and c>0 and b>0; assert tv not in Tm; Tm[tv]=(n,s*c,b)
lin={}
if not nlr: e=P.obj; assert e[0]=='neg' and e[1][0]=='/' and e[1][2][0]=='v'; T=e[1][2][1]; par(e[1][1]); rv=None
else:
    e=P.con[nlr[0]]; assert len(nlr)==1 and P.cl[nlr[0]]==P.cu[nlr[0]]==0; a,b=e[1:]; a=a[1];b=b[1]; assert a[0]=='*' and a[1][0]==a[2][0]=='v'; rv=[j for j in range(P.n) if (P.g.get(j,0) if isinstance(P.g,dict) else P.g[j])][0]; T=[q[1] for q in a[1:] if q[1]!=rv][0]; par(b)      # -T*r - N = 0
print(nm,P.sense,'terms',len(Tm),'T var',T,'bounds',P.lb[T],P.ub[T],'ints',len(P.int)); tv=list(Tm); nv=[Tm[t][0] for t in tv]; A=np.array([Tm[t][1] for t in tv]);B=np.array([Tm[t][2] for t in tv]); assert (A>0).all() and all(P.lb[n]>=0.0099 for n in nv)
g=lambda x:A*x[nv]*(1-np.exp(-B*x[tv]/x[nv])); L=np.zeros(P.n); [L.__setitem__(j,c) for j,c in lin.items()]; N=lambda x:g(x).sum()+L@x
X=[solx(P,q) for q in readsol(nm).values()]; x0=np.array(min(X,key=lambda x:objective(P,x))); r0=N(x0)/x0[T]; print('listed',objective(P,x0),'viol %.1e'%violation(P,x0),'ratio',r0,'T',x0[T])
H=highspy.Highs(); inf=highspy.kHighsInf; I=sorted(P.int)
for a,b in (('output_flag',False),('threads',th),('mip_rel_gap',0.),('mip_abs_gap',1e-3),('mip_feasibility_tolerance',1e-8),('primal_feasibility_tolerance',1e-9)): H.setOptionValue(a,b)
for j in range(P.n): H.addCol(0.,max(P.lb[j],-inf),min(P.ub[j],inf),0,[],[])
for i in range(len(tv)): H.addCol(-1.,-inf,inf,0,[],[])
def add(l,u,r): z=[(j,c) for j,c in r.items() if c]; H.addRow(max(l,-inf),min(u,inf),len(z),[j for j,_ in z],[float(c) for _,c in z])
for k in range(P.m):
    if k not in nlr: add(P.cl[k],P.cu[k],P.J[k])
nc=0; SC=1.
def cut(x,tol):                                      # w_i <= g_i homogeneous of degree 1: tangent = g_t t + g_n n
    global nc; k=0; t,n=x[tv],np.maximum(x[nv],1e-9); u=B*t/n; e=np.exp(-u); gt=A*B*e; gn=A*(1-e-u*e); w=x[P.n:] if len(x)>P.n else np.full(len(tv),1e99); v=A*n*(1-e)
    for i in range(len(tv)):
        if w[i]>v[i]+tol: H.addRow(-inf,0.,3,[P.n+i,tv[i],nv[i]],[1.,-float(gt[i]),-float(gn[i])*(1+0)]); k+=1
    nc+=k; return k
for q in np.concatenate([[0],np.geomspace(.3,60,18)]): y=np.zeros(P.n); y[nv]=1; y[tv]=q; cut(y,0)
cut(x0,0); idx=np.arange(P.n,dtype=np.int32); C_=highspy.HighsVarType.kContinuous; Z=highspy.HighsVarType.kInteger; best,bx=r0,x0; t0=time.time(); done=None
while time.time()-t0<TL:
    lam=best*(1+3e-5) if best>0 else best*(1-3e-5); [H.changeColCost(j,-float(L[j])+(lam if j==T else 0.)) for j in set(lin)|{T}]
    H.changeColsIntegrality(P.n,idx,np.array([Z if j in P.int else C_ for j in range(P.n)])); H.setOptionValue('time_limit',H.getRunTime()+max(5.,TL-(time.time()-t0))); H.setOptionValue('objective_bound',inf); H.run(); inf_=H.getInfo(); ub=-inf_.mip_dual_bound; v=np.array(H.getSolution().col_value); print('lam',lam,'max N-lam T in [%.6g, %.6g]'%(-inf_.objective_function_value,ub),'cuts',nc,'best ratio',best,'%.0fs'%(time.time()-t0),flush=True)
    if ub<=1e-6*abs(best): done=lam; break
    if str(H.getModelStatus())!='HighsModelStatus.kOptimal': break
    k=cut(v,1e-4); y=v[:P.n].copy(); y[I]=np.round(y[I]); H.changeColsIntegrality(P.n,idx,np.array([C_]*P.n)); [H.changeColBounds(j,y[j],y[j]) for j in I]
    for q in range(60):                               # best ratio for this integer choice
        H.setOptionValue('time_limit',1e9); H.run(); w=np.array(H.getSolution().col_value)
        if str(H.getModelStatus())!='HighsModelStatus.kOptimal' or w[T]<1e-6: break
        r=N(w[:P.n])/w[T]; z=w[:P.n].copy(); z[rv]=-r if rv is not None else z[rv] if rv is not None else 0
        if rv is None: z=w[:P.n].copy()
        if r>best and violation(P,z)<1e-6: best,bx=r,z; print('   better ratio',r,flush=True)
        if not cut(w,1e-5): break
    [H.changeColBounds(j,P.lb[j],P.ub[j]) for j in I]
if done:
    # slack: N-lam T<=1e-6|best| and T>=Tmin
    print('proved ratio <=',done); r=rec(nm,-(done+abs(done)*2e-6),'numeric','ratio of a concave profit (perspective of 1-exp) and the cycle time: max N-lam*T<=0 by outer approximation + MILP (HiGHS)',x=list(bx)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
perl -e 'alarm 100; exec @ARGV' .venv/bin/python csched.py csched2a 85 5 2>&1 | cut -c1-260 | tail -14
