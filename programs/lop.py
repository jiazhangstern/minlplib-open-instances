import sys,time; from nl import *; from ledger import rec; import numpy as np, highspy
nm='lop97ic'; P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); n=P.n; K=826; TL=float(sys.argv[1]); TH=int(sys.argv[2]); isint=set(P.int); part={i:i+K for i in range(K)}; part.update({1652+i:1657+i for i in range(5)}); inv={v:k for k,v in part.items()}
# every nonlinear term is z_i*f_i with f_i = x[826+i]; recover coefficients from evaluations on unit vectors
def quad(fun,cand):
    c0=fun(np.zeros(n)); lin=np.zeros(n); 
    E=np.zeros(n)
    for j in cand: E[j]=1; lin[j]=fun(E)-c0; E[j]=0
    q={}
    for i in cand:
        if i in part: p=part[i]; E[i]=E[p]=1; v=fun(E)-c0-lin[i]-lin[p]; E[i]=E[p]=0; q[i]=v
    return c0,lin,q
candset=set(range(2*K)); allv=list(range(n)); t0=time.time()
c0,lo,qo=quad(lambda x:objective(P,x),allv); print('objective parsed',c0,time.time()-t0)
rng=np.random.default_rng(0)
def chk(fun,c,l,q): x=rng.uniform(0,3,n); return abs(fun(x)-(c+l@x+sum(v*x[i]*x[part[i]] for i,v in q.items())))/(1+abs(fun(x)))
ck=max(chk(lambda x:objective(P,x),c0,lo,qo) for _ in range(5)); print('check',ck); assert ck<1e-10
H=highspy.Highs(); H.setOptionValue('threads',TH); H.setOptionValue('time_limit',TL); H.setOptionValue('mip_rel_gap',5e-5); H.setOptionValue('log_file',sys.argv[3] if len(sys.argv)>3 else ''); H.setOptionValue('log_to_console',False); inf=highspy.kHighsInf
# x (n) with f_i replaced by w_i = z_i f_i: w integer in [0,12 z_i]; f_i itself appears only in products and with cost 1e-3*f_i >= 1e-3*w_i
used=np.zeros(n,bool); rows=[]
for k in range(P.m):
    if P.con[k] and P.con[k][0]!='n':
        vs=[j for j in range(n)]; c,l,q=quad(lambda x:activity(P,k,x),allv); assert max(chk(lambda x:activity(P,k,x),c,l,q) for _ in range(3))<1e-9; assert all(l[p]==0 for p in inv); r={j:v for j,v in enumerate(l) if v}; r.update({part[i]:v for i,v in q.items() if abs(v)>1e-12}); rows.append((r,P.cl[k]-c,P.cu[k]-c))
    else: r={j:v for j,v in P.J[k].items() if v}; assert all(j not in inv for j in r); rows.append((r,P.cl[k],P.cu[k]))
print('rows',len(rows),'lin cost on f',set(round(lo[p],6) for p in inv),time.time()-t0,flush=True); assert all(lo[p]>=0 for p in inv)
for j in range(n): c=lo[j]+(qo[inv[j]] if j in inv else 0.); H.addVar(P.lb[j],min(P.ub[j],inf)); H.changeColCost(j,c); j in isint and H.changeColIntegrality(j,highspy.HighsVarType.kInteger)
H.changeObjectiveOffset(c0)
for r,l,u in rows: H.addRow(max(l,-inf),min(u,inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float))
for i,p in part.items(): H.addRow(-inf,0,2,np.array([p,i],dtype=np.int32),np.array([1.,-P.ub[p]]))
s=highspy.HighsSolution(); y=X.copy(); y[list(inv)]=np.round(y[list(inv)])*np.round(y[[inv[p] for p in inv]]); s.col_value=list(y); print('start',H.setSolution(s)); H.run(); I=H.getInfo(); print('bound',I.mip_dual_bound,'primal',I.objective_function_value,'nodes',I.mip_node_count,time.time()-t0)
z=np.array(H.getSolution().col_value)
for j in isint: z[j]=round(z[j])
print('point objective',objective(P,z),'viol',violation(P,z)); best=min([X,z],key=lambda v:objective(P,v)+1e9*(violation(P,v)>1e-6)); ob=objective(P,best)
r=rec(nm,float(min(I.mip_dual_bound,ob)),'numeric','exact linearisation of on/off times frequency, MILP by HiGHS (%d nodes)'%I.mip_node_count,x=list(best)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
