# recorded: arki0018
cd . && cat > arki18.py <<'EOF'
"""arki0018: min sum x_j log(a_j+b_j x_j), x>=0, A x = d (9 rows).  Each term is convex (f''=b(2a+bx)/(a+bx)^2>0), so any multiplier y gives the bound  y'd + sum_j min_{x>=0} [f_j(x) - (A'y)_j x]."""
from nl import *; from ledger import rec; import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, mpmath as mp
P=read('arki0018'); n=P.n; assert P.obj[0]=='+' and P.sense=='min' and not any(P.g.values()); a=np.zeros(n);b=np.zeros(n);seen=set()
for t in P.obj[1:]:
    assert t[0]=='*' and t[1][0]=='log' and t[2][0]=='v' and t[1][1][0]=='+' and len(t[1][1])==3; j=t[2][1]; c,l=t[1][1][1:]; assert c[0]=='n' and l[0]=='*' and l[1][0]=='n' and l[2]==('v',j) and j not in seen; seen.add(j); a[j]=float(c[1]); b[j]=float(l[1][1])
print('terms',len(seen),'of',n,'a>0,b>0',(a[list(seen)]>0).all(),(b[list(seen)]>0).all()); lin=[j for j in range(n) if j not in seen]; assert all(l==0 for l in P.lb) and all(u==np.inf for u in P.ub)
assert all(P.cl[k]==P.cu[k] and (not P.con[k] or P.con[k]==('n','0')) for k in range(P.m)); A=sp.csr_matrix(([c for k in range(P.m) for c in P.J[k].values()],([k for k in range(P.m) for c in P.J[k]],[j for k in range(P.m) for j in P.J[k]])),shape=(P.m,n)); d=np.array(P.cl); I=np.array(sorted(seen))
X=[solx(P,q) for q in readsol('arki0018').values()]; x0=min(X,key=lambda x:objective(P,x)); print('listed',objective(P,x0),violation(P,x0),'linear-only vars',len(lin))
def inner(s):                                # argmin_{x>=0} x log(a+bx) - s x ; derivative log(a+bx)+bx/(a+bx) increasing in x
    x=np.zeros(n); u=np.log(np.maximum(a,1e-300))
    q=s>np.log(a); w=np.maximum(a,np.exp(np.minimum(s,50)-.5)); t=np.log(w)          # solve t+1-a e^-t = s
    for _ in range(60): f=t+1-a*np.exp(-t)-s; t=t-f/(1+a*np.exp(-t))
    x[q]=(np.exp(t[q])-a[q])/b[q]; return np.maximum(x,0)
AT=A.T.tocsr(); y=np.zeros(P.m); best=-np.inf
def D(y): s=AT@y; x=inner(s); return y@d+np.sum(np.where(x>0,x*np.log(a+b*x),0)-s*x),d-A@x,x,s
v,g,x,s=D(y)
for it in range(300):
    w=np.where(x>0,(a+b*x)**2/(b*(2*a+b*x)),0); H=(A@sp.diags(w)@AT).toarray()+1e-14*np.eye(P.m)*max(1,1); dy=np.linalg.lstsq(H,g,rcond=1e-14)[0]; t=1.
    while t>1e-14 and D(y+t*dy)[0]<v+1e-4*t*(g@dy)*(g@dy>0): t/=2
    y=y+t*dy; v2,g,x,s=D(y); done=abs(v2-v)<1e-16 and abs(g).max()<1e-10; v=v2
    if done: break
print('it',it,'dual',v,'residual',abs(g).max(),'primal of x',objective(P,x),violation(P,x))
mp.mp.dps=40                                 # certified value of the dual bound at the rounded y: closed form of each inner minimum via its stationary point, evaluated with a rigorous tangent bound
yy=[mp.mpf(float(t)) for t in y]; Ac=A.tocsc(); tot=mp.fsum(yy[k]*mp.mpf(repr(float(d[k]))) for k in range(P.m)); w=[]
for j in range(n):
    sj=mp.fsum(yy[Ac.indices[p]]*mp.mpf(repr(float(Ac.data[p]))) for p in range(Ac.indptr[j],Ac.indptr[j+1])); aj,bj=mp.mpf(repr(float(a[j]))),mp.mpf(repr(float(b[j])))
    if sj<=mp.log(aj): continue              # derivative >=0 on x>=0: minimum 0 at x=0
    t=mp.log(aj+bj*mp.mpf(float(x[j])))
    for _ in range(6): t-=(t+1-aj*mp.exp(-t)-sj)/(1+aj*mp.exp(-t))
    xj=(mp.exp(t)-aj)/bj; r=abs(t+1-aj*mp.exp(-t)-sj); w.append(xj*t-sj*xj-r*(xj+1))      # convex: f>=f(xj)+f'(xj)(x-xj), residual r~1e-39
val=tot+mp.fsum(w); lb=float(val)-1e-15; print('dual bound (40 digits)',mp.nstr(val,18)); r=rec('arki0018',lb,'rigorous','objective is separable convex (f\'\'=b(2a+bx)/(a+bx)^2>0) with 9 linear rows; Lagrangian dual solved by Newton, value evaluated with 40 digits',x=list(x) if violation(P,x)<1e-9 and objective(P,x)<=objective(P,x0)+1e-12 else list(x0)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
.venv/bin/python arki18.py 2>&1 | tail -7 | cut -c1-300
.venv/bin/python - <<'EOF' 2>&1 | cut -c1-420
from show import *
P=read('arki0021'); print(P.obj[0],len(P.obj),[str(t)[:200] for t in P.obj[1:]][:2]); t=P.obj
while t[0] in('*','neg','+') and len(t)<=3: t=t[-1]
print(t[0],len(t),s(t[1]),'|',s(t[2]),'|',s(t[-1])); import re; from collections import Counter; print(Counter(re.sub(r'\d+\.?\d*(e-?\d+)?','#',re.sub(r'x\d+','x',s(u))) for u in t[1:]).most_common(5))
EOF
