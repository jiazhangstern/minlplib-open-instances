# recorded: ex7_3_5
cd . && cat > ex735.py <<'EOF'
"""ex7_3_5: x10 enters only through |x_i-c_i|<=w_i*x10, so if the model is infeasible for x10=T it is infeasible for every x10<=T.  Free: x0,x1,w=x2 (3-D), two equalities."""
from ivbb import *; from ledger import rec
P=read('ex7_3_5'); S=[solx(P,d) for d in readsol('ex7_3_5').values()]
for x in S: print('listed',objective(P,x),'viol %.1e'%violation(P,x),np.array(x)[[0,1,2]])
ub=min(objective(P,x) for x in S if violation(P,x)<=1e-9); rel=float(sys.argv[1]); thr=ub*(1-rel); lin=[k for k in range(P.m) if P.J[k].get(10)]; B={0:[-np.inf,np.inf],1:[-np.inf,np.inf]}
for k in lin:
    (j,c),=[(j,c) for j,c in P.J[k].items() if j!=10 and c]; w=P.J[k][10]; assert w<0 and np.isfinite(P.cu[k]) and not np.isfinite(P.cl[k]) and abs(c)==1 or print('row',k,P.J[k],P.cl[k],P.cu[k]); r=P.cu[k]-w*thr
    if c>0: B[j][1]=min(B[j][1],up(up(r/c)))
    else: B[j][0]=max(B[j][0],dn(dn(r/c)))
print('threshold',thr,'boxes',B,'x2',P.lb[2],P.ub[2]); P.lb=list(P.lb);P.ub=list(P.ub); P.lb[10]=P.ub[10]=thr; G=Prog(P,[0,1,2,10]); G.rest=[k for k in G.rest if k not in lin]
L=[(np.array([[B[0][0],B[1][0],P.lb[2]]]),np.array([[B[0][1],B[1][1],P.ub[2]]]))]; n=0; t0=time.time(); tl=float(sys.argv[2]); W0=(L[0][1]-L[0][0])[0]; pad=lambda a:np.concatenate([a,np.full((len(a),1),thr)],1)
while L and time.time()-t0<tl:
    l,h=L.pop()
    if len(l)>20000: L.append((l[20000:],h[20000:])); l,h=l[:20000],h[:20000]
    n+=len(l); c=(l+h)/2; rad=pad(up(np.maximum(h-c,c-l))); rad[:,3]=0; _,R=G.run(pad(l),pad(h)); _,Rc=G.run(pad(c),pad(c),False); k=np.ones(len(l),bool)
    for (r,a,b),(rc,_,_) in zip(R,Rc): p,q=tight(r,rc,rad); k&=~((q<a)|(p>b))
    l,h=l[k],h[k]
    if len(l):
        w=(h-l)/W0; i=w.argmax(1); r=np.arange(len(l)); m=(l[r,i]+h[r,i])/2; h1=h.copy();h1[r,i]=m; l2=l.copy();l2[r,i]=m; L.append((np.concatenate([l,l2]),np.concatenate([h1,h])))
        if w.max()<1e-12: print('stuck',l[0],h[0]); break
print('boxes',n,'infeasible at threshold:',not L,'%.0fs'%(time.time()-t0), '' if not L else (L[-1][0][0],L[-1][1][0]))
if not L: x=min((x for x in S if violation(P,x)<=1 ),key=lambda x:violation(P,x)); r=rec('ex7_3_5',thr,'rigorous','model proved infeasible with the objective variable fixed at the bound; 3-D interval branch and bound, %d boxes'%n); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','relgap','closed')})
EOF
PYTHONWARNINGS=ignore perl -e 'alarm 100; exec @ARGV' .venv/bin/python ex735.py 6e-5 80 2>&1 | cut -c1-300
cat > ship.py <<'EOF'
"""shiporig: x0,x1,x2 appear only in lower-bound rows and increase the objective, so at given (x3,x4,x9) each takes its smallest value.
Eliminate x5=x3+sqrt(x4^2-x9^2), q=x9/2*(.8x3+x4/3), x_{6+i}=q x_i.  Rows 4-6: x_{6+i} x9/2>=2.2(k_i x5)^{4/3}; rows 7-9: x_{6+i}>=k_i x5; rows 10-15: x_i>=.2+a_i x3, .2+a_i x4; x_i>=1.05.
objective=.0039(x3+x4)/x5*sum c_i max(...)."""
import numpy as np, numba as nb, sys, time; from nl import *; from ledger import rec
P=read('shiporig'); K=np.array([8.4652734375,9.65006510416667,8.8716796875]); C=np.array([495.,385.,315.]); A=np.array([.0111771747883801,.0137655360411427,.0155663872253648])
def F(x3,x4,x9):
    x5=x3+np.sqrt(x4*x4-x9*x9); q=.5*x9*(.8*x3+.333333333333333*x4); v=[max(1.05,.2+a*x3,.2+a*x4,k*x5/q,2.2*(k*x5)**1.33333333333333/(.5*x9*q)) for a,k in zip(A,K)]; return .0039*(x3+x4)*(C@np.array(v))/x5,v,x5,q
sol=solx(P,next(iter(readsol('shiporig').values()))); print('model',objective(P,sol),'reduced',F(sol[3],sol[4],sol[9])[0]); from scipy.optimize import minimize
f=lambda u:F(*u)[0] if u[1]>=u[2]>=1 and u[0]>-1e3 and u[0]+math.sqrt(u[1]**2-u[2]**2)>0 and .8*u[0]+u[1]/3>0 else 1e9
rng=np.random.default_rng(0); best=min((minimize(f,[s[3],s[4],s[9]] if i==0 else [rng.uniform(1,200),*sorted(rng.uniform(1,200,2))[::-1]],method='Nelder-Mead',options=dict(xatol=1e-11,fatol=1e-13,maxiter=3000)) for s in [sol] for i in range(40)),key=lambda r:r.fun); print('best local',best.fun,best.x,F(*best.x)[1:3])
print('bounds',P.lb,P.ub)
EOF
.venv/bin/python ship.py 2>&1 | cut -c1-300
