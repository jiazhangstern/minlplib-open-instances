"""routingdelay_proj: rows sum_k x^2/(A-y_k+B x) - C x <= 0 with affine positive denominators: quadratic-over-linear, jointly convex.  One epigraph variable per term, tangent planes, MILP by HiGHS."""
import sys,time,numpy as np,highspy; from nl import *; from ledger import rec
nm='routingdelay_proj'; TL=float(sys.argv[1]); th=int(sys.argv[2]); P=read(nm); TT=[]; rows=[]; assert P.sense=='min' and P.obj[0]!='+' 
def aff(e,s,o):
    k=e[0]
    if k=='n': o[-1]=o.get(-1,0)+s*float(e[1])
    elif k=='v': o[e[1]]=o.get(e[1],0)+s
    elif k=='neg': aff(e[1],-s,o)
    elif k=='+': [aff(b,s,o) for b in e[1:]]
    elif k=='-': aff(e[1],s,o); aff(e[2],-s,o)
    elif k=='*' and e[1][0]=='n' and len(e)==3: aff(e[2],s*float(e[1][1]),o)
    else: raise ValueError(str(e)[:100])
    return o
for k in range(P.m):
    if not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0): rows.append((P.cl[k],P.cu[k],dict((j,c) for j,c in P.J[k].items() if c))); continue
    assert P.cl[k]==-np.inf; r=dict((j,c) for j,c in P.J[k].items() if c); c0=0; ts=P.con[k][1:] if P.con[k][0]=='+' else [P.con[k]]
    for t in ts:
        if t[0]=='/': assert t[1][0]=='^' and t[1][1][0]=='v' and float(t[1][2][1])==2; d=aff(t[2],1.,{}); r[P.n+len(TT)]=1.; TT.append((t[1][1][1],d))
        else:
            for j,c in aff(t,1.,{}).items():
                if j==-1: c0+=c
                else: r[j]=r.get(j,0)+c
    rows.append((-np.inf,P.cu[k]-c0,r))
X=[solx(P,q) for q in readsol(nm).values()]; x0=np.array(min(X,key=lambda x:objective(P,x))); print('listed',objective(P,x0),'viol %.1e'%violation(P,x0),'terms',len(TT),flush=True)
den=lambda x,d:d.get(-1,0)+sum(c*x[j] for j,c in d.items() if j>=0); H=highspy.Highs(); I=set(P.int); inf=highspy.kHighsInf
for a,b in (('output_flag',False),('threads',th),('mip_rel_gap',2e-5),('mip_feasibility_tolerance',1e-7),('primal_feasibility_tolerance',1e-9)): H.setOptionValue(a,b)
for j in range(P.n): H.addCol(float(P.g.get(j,0) if isinstance(P.g,dict) else P.g[j]),max(P.lb[j],-inf),min(P.ub[j],inf),0,[],[])
for _ in TT: H.addCol(0.,0.,inf,0,[],[])
def add(l,u,r): z=[(j,c) for j,c in r.items() if c]; H.addRow(max(l,-inf),min(u,inf),len(z),[j for j,_ in z],[c for _,c in z])
for l,u,r in rows: add(l,u,r)
# valid sign facts: the quotient bound needs a positive denominator (D>0 is implied by the model's domain); impose D>=1e-6
for i,(x,d) in enumerate(TT): add(1e-6-d.get(-1,0),np.inf,{j:c for j,c in d.items() if j>=0})
print('min denominator at listed',min(den(x0,d) for _,d in TT)); nc=0
def cut(v,tol):                                 # x^2/D >= 2 r x - r^2 D for every r (r=x0/D0)
    global nc; k=0
    for i,(x,d) in enumerate(TT):
        D=den(v,d); 
        if D<=1e-9: continue
        r=v[x]/D; val=v[x]*r
        if val-v[P.n+i]>tol: q={P.n+i:1.,x:-2*r}; [q.__setitem__(j,q.get(j,0)+r*r*c) for j,c in d.items() if j>=0]; add(-r*r*d.get(-1,0),np.inf,q); k+=1
    nc+=k; return k
cut(np.concatenate([x0,np.zeros(len(TT))]),1e-12); t0=time.time(); idx=np.arange(P.n,dtype=np.int32); C_=highspy.HighsVarType.kContinuous; Z=highspy.HighsVarType.kInteger; bd=-np.inf
for it in range(60):
    H.run(); v=np.array(H.getSolution().col_value); k=cut(v,1e-7)
    if not k: break
print('LP',H.getInfo().objective_function_value,'cuts',nc,'rounds',it,'%.0fs'%(time.time()-t0),flush=True); best=objective(P,x0)
while time.time()-t0<TL:
    H.changeColsIntegrality(P.n,idx,np.array([Z if j in I else C_ for j in range(P.n)])); H.setOptionValue('time_limit',H.getRunTime()+max(5.,TL-(time.time()-t0))); H.run(); bd=max(bd,H.getInfo().mip_dual_bound); v=np.array(H.getSolution().col_value); y=v[:P.n].copy(); y[list(I)]=np.round(y[list(I)]); print('MILP bound',bd,'point',H.getInfo().objective_function_value,'cuts',nc,'best',best,'%.0fs'%(time.time()-t0),flush=True)
    if best-bd<2.5e-5*abs(best): break
    k=cut(v,1e-7); H.changeColsIntegrality(P.n,idx,np.array([C_]*P.n)); [H.changeColBounds(j,y[j],y[j]) for j in I]
    for q in range(40):
        H.setOptionValue('time_limit',1e9); H.run(); w=np.array(H.getSolution().col_value)
        if len(w)<P.n or str(H.getModelStatus())!='HighsModelStatus.kOptimal': break
        if violation(P,w[:P.n])<1e-7 and objective(P,w[:P.n])<best: best=objective(P,w[:P.n]); x0=w[:P.n].copy()
        if not cut(w,1e-8): break
    [H.changeColBounds(j,P.lb[j],P.ub[j]) for j in I]
r=rec(nm,bd-1e-7*abs(bd),'numeric','jointly convex (x^2 over positive affine): one epigraph variable per term, tangent planes, MILP by HiGHS',x=list(x0)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
