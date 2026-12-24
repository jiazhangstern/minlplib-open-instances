# recorded: etamac
cd . && cat > etamac.py <<'EOF'
import re; from show import *; from ledger import rec; import numpy as np, highspy
nz=lambda r:{j:c for j,c in r.items() if c}; P=read('etamac'); X=np.array(min([solx(P,z) for z in readsol('etamac').values()],key=lambda x:objective(P,x))); UB=objective(P,X); num=r'([\d.e+-]+)'
obj={int(j):float(c) for c,j in re.findall(num+r'\*log\(x(\d+)\)',s(P.obj))}; rng=np.random.default_rng(0)
g=np.zeros(P.n); 
for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)): g[j]=c
def ob(x): return -sum(c*np.log(x[j]) for j,c in obj.items())+g@x
x=rng.uniform(1,3,P.n); off=objective(P,x)-ob(x); x=rng.uniform(1,5,P.n); assert abs(objective(P,x)-ob(x)-off)<1e-10; print('constant',off)
R=[]; lin=[]
for k in range(P.m):
    J=nz(P.J[k])
    if P.con[k] and P.con[k][0]!='n':
        e=s(P.con[k]); a=re.search(r'\(%s\*\(x(\d+)\^-%s\)\) \+ '%(num,num),e); b=re.search(r'\(\(%s\*\(x(\d+)\^-%s\)\)\*\(x(\d+)\^-%s\)\)'%(num,num,num),e); p4=float(re.search(r'\)\^-%s\)$'%num,e).group(1)); (y,c1),=J.items(); assert c1==1 and P.cl[k]==P.cu[k]
        if a: A,i,p1=float(a.group(1)),int(a.group(2)),float(a.group(3))
        else: A,i,p1=float(re.search(r'\)\) \+ %s\)\^'%num,e).group(1)),None,0.
        B,j,p2,l,p3=float(b.group(1)),int(b.group(2)),float(b.group(3)),int(b.group(4)),float(b.group(5)); rho=1/p4; assert p1<=rho+1e-9 and p2+p3<=rho+1e-9,(p1,p2+p3,rho); R.append((k,y,A,i,p1,B,j,p2,l,p3,p4,P.cl[k]))
        def F(x,t): k,y,A,i,p1,B,j,p2,l,p3,p4,c=t; return (A*(x[i]**-p1 if i is not None else 1)+B*x[j]**-p2*x[l]**-p3)**-p4
        for _ in range(5): x=rng.uniform(1,5,P.n); assert abs(activity(P,k,x)-(x[y]-F(x,R[-1])))<1e-10
    else: lin.append((J,P.cl[k],P.cu[k]))
print('concave production rows',len(R),'linear rows',len(lin),'UB',UB,'viol',violation(P,X))
def grad(x,t):
    k,y,A,i,p1,B,j,p2,l,p3,p4,c=t; a=A*(x[i]**-p1 if i is not None else 1); b=B*x[j]**-p2*x[l]**-p3; v=(a+b)**-p4; d=p4*(a+b)**(-p4-1); gr={j:d*b*p2/x[j],l:d*b*p3/x[l]}
    if i is not None: gr[i]=d*a*p1/x[i]
    return v,gr
for t in R:                                           # tangent of a concave function lies above it
    for _ in range(500):
        x,z=np.exp(rng.uniform(-1.5,3,(2,P.n))); v,gr=grad(x,t); assert F(z,t)<=v+sum(c*(z[q]-x[q]) for q,c in gr.items())+1e-9
H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('primal_feasibility_tolerance',1e-9); H.setOptionValue('dual_feasibility_tolerance',1e-9); inf=highspy.kHighsInf; lb=np.array(P.lb,float); ub=np.array(P.ub,float); big=1e4
for j in range(P.n): H.addVar(max(lb[j],-inf),min(ub[j],inf)); H.changeColCost(j,g[j])
T={}; n=P.n
for q in obj: T[q]=n; H.addVar(-100,100); H.changeColCost(n,1.); n+=1        # t >= -c log x
rows=[]
def row(r,l,u): H.addRow(max(l,-inf),min(u,inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float)); rows.append((dict(r),l,u))
for r in lin: row(*r)
def addcuts(x,tol):
    a=0
    for t in R:
        z=np.maximum(x,lb); z=np.where(np.isfinite(z),z,1.); v,gr=grad(z,t); y=t[1]
        if x[y]-t[-1]>v+tol: r={q:-c for q,c in gr.items()}; r[y]=1.; row(r,-np.inf,t[-1]+v-sum(c*z[q] for q,c in gr.items())+1e-11); a+=1
    for q,c in obj.items():
        z=max(x[q],1e-3)
        if -c*np.log(z)>x[T[q]]+tol: row({T[q]:1.,q:c/z},-c*np.log(z)+c-1e-12,np.inf); a+=1
    return a
x0=np.r_[X,np.full(len(obj),-1e9)]; x0[[t[1] for t in R]]+=1; addcuts(x0,-1)
for it in range(200):
    H.run(); assert H.getModelStatus()==highspy.HighsModelStatus.kOptimal,H.getModelStatus(); x=np.array(H.getSolution().col_value); v=H.getInfo().objective_function_value+off; a=addcuts(x,1e-9)
    if it%10==0 or not a: print(it,'LP bound',v,'cuts',a)
    if not a or UB-v<1e-8: break
# weak duality recomputed from the multipliers
d=np.r_[g,np.ones(len(obj))]; L=off
for y,(r,l,u) in zip(H.getSolution().row_dual,rows[:H.getNumRow()]):
    if abs(y)<1e-13: continue
    b=l if y>0 else u; assert np.isfinite(b); L+=y*b
    for q,c in r.items(): d[q]-=y*c
l=np.r_[lb,np.full(len(obj),-100.)]; u=np.r_[ub,np.full(len(obj),100.)]; tail=0
for q in range(n):
    b=l[q] if d[q]>0 else u[q]
    if np.isfinite(b): L+=d[q]*b
    else: tail=max(tail,abs(d[q]))
print('recomputed dual bound',L,'largest reduced cost on an unbounded side',tail)
r=rec('etamac',float(min(v,L)-1e-7),'numeric-cert','production equalities relaxed to concave upper limits (nested CES): convex program, tangent cuts, bound recomputed from LP multipliers',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
.venv/bin/python etamac.py | cut -c1-250; tail -n +8 runs/waterc_1.log | cut -c1-200; echo; tail -n +9 runs/waterd_z.log | cut -c1-200
