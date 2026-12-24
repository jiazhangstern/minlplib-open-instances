# recorded: pricing050, routingdelay_proj
cd . && cat > pricing.py <<'EOF'
"""pricing050: min c.x s.t. sum_j f_ij(x_j)>=r_i, 0<=x<=10, f=a x exp(-k x^p), p in {1,2,3}: f''<0 on [0,10] (checked for each term), so the problem is convex; bound = Lagrangian dual, each 1-d minimum taken by a verified tangent bound"""
from nl import *; from ledger import rec; from ipo import Loc; import numpy as np, re, mpmath as mp
P=read('pricing050'); n=P.n; T=[]; assert P.sense=='max' and not P.int
def leaf(e):                                   # neg(exp((-k*(x^p)))*(a*x)) -> i,a,k,p
    assert e[0]=='neg' and e[1][0]=='*'; ex,lin=e[1][1:]; assert ex[0]=='exp' and lin[0]=='*' and lin[1][0]=='n' and lin[2][0]=='v'; a=float(lin[1][1]); j=lin[2][1]; q=ex[1]
    if q[0]=='neg': k=-1. if q[1][0]!='*' else -float(q[1][1][1]); b=q[1] if q[1][0]!='*' else q[1][2]
    else: assert q[0]=='*' and q[1][0]=='n'; k=float(q[1][1]); b=q[2]
    p=1 if b==('v',j) else int(float(b[2][1])); assert b==('v',j) or (b[0]=='^' and b[1]==('v',j)); return j,a,-k,p
A=np.zeros((P.m,n));K=np.zeros((P.m,n));E=np.ones((P.m,n)); rhs=np.zeros(P.m)
for i in range(P.m):
    assert P.cl[i]==-np.inf and not any(P.J[i].values()); rhs[i]=-P.cu[i]
    for t in P.con[i][1:]: j,a,k,p=leaf(t); assert A[i,j]==0 and a>0 and k>0; A[i,j],K[i,j],E[i,j]=a,k,p
# f=a x e^{-u}, u=k x^p: f''=a k p x^{p-1} e^{-u}(p u-(p+1)) <0  <=>  p*k*10^p < p+1
assert (E*K*10.**E<E+1)[A>0].all(); c=-np.array([P.g.get(j,0) if isinstance(P.g,dict) else P.g[j] for j in range(n)],float); assert (np.array(P.lb)==0).all() and (np.array(P.ub)==10).all()
f=lambda x:A*x*np.exp(-K*x**E); df=lambda x:A*np.exp(-K*x**E)*(1-E*K*x**E); xs=[solx(P,q) for q in readsol('pricing050').values()]; x0=max(xs,key=lambda x:objective(P,x)); print('listed',objective(P,x0),violation(P,x0))
def inner(y):                                  # argmin_x c x - sum_i y_i f_i(x): convex, bisection on the derivative
    l=np.zeros(n);h=np.full(n,10.); 
    for _ in range(70): m=(l+h)/2; g=c-y@df(m); l=np.where(g<0,m,l);h=np.where(g<0,h,m)
    return (l+h)/2
def dual(y): x=inner(y); g=c-y@df(x); v=c*x-y@f(x)-np.where((x>1e-12)&(x<10-1e-12),abs(g)*10,np.where(x<=1e-12,np.maximum(-g,0)*10,np.maximum(g,0)*10)); return y@rhs+v.sum(),x,rhs-f(x).sum(1)
from scipy.optimize import minimize
r=minimize(lambda y:(-dual(y)[0],-dual(y)[2]),np.ones(P.m),jac=True,bounds=[(0,None)]*P.m,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-16,gtol=1e-11)); y=r.x; v,x,g=dual(y); print('dual',v,'y',y,'residual',g); L=Loc(P,tol=1e-10,it=500,cpu=20); q=L(np.array(x)); print('ipopt',q[1],q[2]); xb=q[0] if q[2]<1e-9 and q[1]>objective(P,x0) else x0
R=rec('pricing050',-(v-1e-9*abs(v)),'rigorous','hidden convexity (each demand term a x exp(-k x^p) is concave on [0,10]); Lagrangian dual bound',x=list(xb)); print({k:R[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
.venv/bin/python pricing.py 2>&1 | tail -5 | cut -c1-300
cat > rdelay.py <<'EOF'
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
EOF
perl -e 'alarm 60; exec @ARGV' .venv/bin/python rdelay.py 25 4 2>&1 | cut -c1-250 | tail
