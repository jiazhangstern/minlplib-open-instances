# recorded: procurement1mot
cd . && cat > procure.py <<'EOF'
"""procurement1*: maximise sum of w*(a*log((C-x)/x)+b)*x + linear over MILP constraints.  x*log((C-x)/x) has second derivative -1/x-1/(C-x)-C/(C-x)^2 < 0 on (0,C): concave.
Outer approximation: hypograph variables + tangent cuts (globally valid), MILP by HiGHS; the MILP bound is a valid dual bound."""
import sys,time,numpy as np,highspy; from nl import *; from ledger import rec
nm=sys.argv[1]; TL=float(sys.argv[2]); th=int(sys.argv[3]); P=read(nm); assert P.sense=='max' and all(not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0) for k in range(P.m))
lin=np.zeros(P.n); K=[0.]; U={}                   # U[x]=(coef of x*log((C-x)/x), C)
def isl(e): return e[0]=='log' and e[1][0]=='/' and e[1][1][0]=='-' and e[1][1][1][0]=='n' and e[1][1][2]==e[1][2] and e[1][2][0]=='v'
def walk(e,s):
    o=e[0]
    if o=='+': [walk(b,s) for b in e[1:]]
    elif o=='neg': walk(e[1],-s)
    elif o=='-' and len(e)==3: walk(e[1],s); walk(e[2],-s)
    elif o=='n': K[0]+=s*float(e[1])
    elif o=='v': lin[e[1]]+=s
    elif o=='*' and len(e)==3 and e[1][0]=='n': walk(e[2],s*float(e[1][1]))
    elif o=='*' and len(e)==3 and e[2][0]=='v': mulx(e[1],e[2][1],s)
    else: raise ValueError(str(e)[:200])
def mulx(e,x,s):                                  # e * x
    o=e[0]
    if o=='+': [mulx(b,x,s) for b in e[1:]]
    elif o=='neg': mulx(e[1],x,-s)
    elif o=='n': lin[x]+=s*float(e[1])
    elif o=='*' and e[1][0]=='n' and len(e)==3: mulx(e[2],x,s*float(e[1][1]))
    elif isl(e): assert e[1][2][1]==x; C=float(e[1][1][1][1]); a,c=U.get(x,(0.,C)); assert c==C; U[x]=(a+s,C)
    else: raise ValueError(str(e)[:200])
walk(P.obj,1.)
for j,c in enumerate(P.g if isinstance(P.g,(list,np.ndarray)) else [P.g.get(j,0) for j in range(P.n)]): lin[j]+=c
xs=sorted(U); a=np.array([U[j][0] for j in xs]);C=np.array([U[j][1] for j in xs]); print(nm,'log terms',len(xs),'min coef',a.min(),'C',sorted(set(C))[:6],'const',K[0]); assert (a>0).all()
h=lambda x:np.where(x>0,x*np.log(np.maximum(C-x,1e-300)/np.maximum(x,1e-300)),0.); dh=lambda x:np.log((C-x)/x)-C/(C-x)
X=[solx(P,q) for q in readsol(nm).values()]; x0=max(X,key=lambda x:objective(P,x)); ev=lambda x:K[0]+lin@x+a@h(np.array(x)[xs]); print('listed',objective(P,x0),'mine',ev(np.array(x0)),'viol %.1e'%violation(P,x0))
H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',th); H.setOptionValue('mip_rel_gap',1e-6); H.setOptionValue('mip_feasibility_tolerance',1e-9); H.setOptionValue('primal_feasibility_tolerance',1e-9); inf=highspy.kHighsInf; I=set(P.int); ub=np.array(P.ub,float)
for q,j in enumerate(xs): ub[j]=min(ub[j],C[q]*(1-1e-9))
for j in range(P.n): H.addCol(-lin[j],max(P.lb[j],-inf),min(ub[j],inf),0,[],[])
for q in range(len(xs)): H.addCol(-a[q],-inf,float(C[q]),0,[],[])
for k in range(P.m): z=[(j,c) for j,c in P.J[k].items() if c]; H.addRow(max(P.cl[k],-inf),min(P.cu[k],inf),len(z),[j for j,_ in z],[c for _,c in z])
nc=0
def cuts(x,all_=False):                           # t_q <= h(x0)+h'(x0)(x-x0)
    global nc; v=np.clip(np.array(x)[xs],1e-7*C,C*(1-1e-7)); hv,g=h(v),dh(v)
    for q in range(len(xs)): H.addRow(-inf,float(hv[q]-g[q]*v[q])+1e-12*abs(g[q]),2,[P.n+q,xs[q]],[1.,-float(g[q])]); nc+=1
for f in (1e-4,1e-3,.01,.03,.08,.15,.2178,.3,.4,.55,.7,.85,.95): y=np.zeros(P.n); y[xs]=C*f; cuts(y)
cuts(x0); t0=time.time(); best=ev(np.array(x0)); bx=np.array(x0); bd=np.inf
for it in range(40):                              # LP rounds
    H.changeColsIntegrality(P.n,np.arange(P.n,dtype=np.int32),np.array([highspy.HighsVarType.kContinuous]*P.n)); H.run(); v=np.array(H.getSolution().col_value); L=-H.getInfo().objective_function_value+K[0]; true=ev(v[:P.n])
    if L-true<1e-7*max(1,abs(L)): break
    cuts(v[:P.n])
print('LP rounds',it,'relaxation',L,'%.0fs'%(time.time()-t0),flush=True)
for it in range(60):
    H.changeColsIntegrality(P.n,np.arange(P.n,dtype=np.int32),np.array([highspy.HighsVarType.kInteger if j in I else highspy.HighsVarType.kContinuous for j in range(P.n)])); H.setOptionValue('time_limit',H.getRunTime()+max(10.,TL-(time.time()-t0))); H.run(); inf_=H.getInfo(); bd=min(bd,-inf_.mip_dual_bound+K[0]); v=np.array(H.getSolution().col_value)
    if len(v)<P.n: print('no point'); break
    y=v[:P.n].copy(); y[list(I)]=np.round(y[list(I)]); lb=y.copy()
    # fix integers, polish the continuous part with LP cuts
    H.changeColsIntegrality(P.n,np.arange(P.n,dtype=np.int32),np.array([highspy.HighsVarType.kContinuous]*P.n)); cuts(y); [H.changeColBounds(j,y[j],y[j]) for j in I]
    for r in range(30):
        H.setOptionValue('time_limit',1e9); H.run(); w=np.array(H.getSolution().col_value)[:P.n]; o=ev(w); 
        if o>best and violation(P,w)<1e-8: best=o;bx=w.copy()
        if -H.getInfo().objective_function_value+K[0]-o<1e-8*max(1,abs(o)): break
        cuts(w)
    [H.changeColBounds(j,P.lb[j],ub[j]) for j in I]; print('it',it,'bound',bd,'best',best,'cuts',nc,'%.0fs'%(time.time()-t0),flush=True)
    if bd-best<5e-6*max(1,abs(best)) or time.time()-t0>TL: break
r=rec(nm,bd+1e-7*abs(bd),'numeric','objective is concave (x log((C-x)/x)), constraints are mixed-integer linear: tangent outer approximation solved by HiGHS',x=list(bx)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
perl -e 'alarm 112; exec @ARGV' .venv/bin/python procure.py procurement1mot 80 4 2>&1 | cut -c1-260 | tail -14
