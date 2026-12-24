# recorded: hhfair
cd . && cat > hhfair.py <<'EOF'
"""hhfair: min -(x12 x13^.944 x14^.891136).  log of the product is concave in the variables (CES aggregators concave, positive); x9 (x6-.255905x0)=1 is relaxed to x9>=1/(..), convex because row e20 keeps
the bracket positive.  Any supporting hyperplanes give a valid LP bound: log U(x) <= log U(x*)+grad.(x-x*),  1/s >= 2/s*-s/s*^2."""
from ipo import *; import highspy; from scipy.optimize import linprog; from ledger import rec
P=read('hhfair'); S=[solx(P,d) for d in readsol('hhfair').values()]; L=Loc(P,tol=1e-13); X=[(objective(P,x),violation(P,x),x) for x in S]
for x in S[:]: y,o,v,st=L(np.array(x)); X.append((o,v,list(y)))
for o,v,_ in X: print('candidate %.12f viol %.1e'%(o,v))
o,v,x=min((t for t in X if t[1]<1e-8),key=lambda t:t[0]); n=P.n; e=[1.,.944,.891136]; g=np.zeros(n); c0=0.
for i in range(3):
    c=x[i]; l=1004.72366-x[3+i]-x[9+i]; q=.5*math.sqrt(c)+.5*math.sqrt(l); u=.01*q*q; c0+=e[i]*math.log(u); g[i]+=e[i]*2/q*.25/math.sqrt(c); z=e[i]*2/q*.25/math.sqrt(l); g[3+i]-=z; g[9+i]-=z
A=[];b=[];E=[];f=[]
for k in range(3,P.m):
    r=np.zeros(n)
    if k in (3,4,5): i=k-3; s=x[6+i]-.255905*x[i]; assert s>0; r[9+i]=-1; r[6+i]=-1/s**2; r[i]=.255905/s**2; A.append(r);b.append(-2/s); continue      # -(x9) - s/s*^2 <= -2/s*
    for j,c in P.J[k].items(): r[j]=c
    if P.cl[k]==P.cu[k]: E.append(r);f.append(P.cl[k])
    elif np.isfinite(P.cu[k]) and P.cu[k]<1e300: A.append(r);b.append(P.cu[k])
    else: A.append(-r);b.append(-P.cl[k])
B=[(None if P.lb[j]<-1e300 else P.lb[j],None if P.ub[j]>1e300 else P.ub[j]) for j in range(n)]; B[12]=B[13]=B[14]=(0,1); B[9]=B[10]=B[11]=(0,None)
R=linprog(-g,A_ub=np.array(A),b_ub=b,A_eq=np.array(E),b_eq=f,bounds=B,method='highs'); mx=c0-g@np.array(x)-R.fun; lb=-math.exp(mx); print('LP',R.status,'dual bound',lb,'primal',o)
# independent re-evaluation from multipliers: residual costs must be absorbed by finite bounds
y=-R.ineqlin.marginals; w=-R.eqlin.marginals; y=np.maximum(y,0); red=g-np.array(A).T@y-np.array(E).T@w; val=np.dot(b,y)+np.dot(f,w); cap=np.array([1e4 if q[1] is None else q[1] for q in B]); low=np.array([-1e4 if q[0] is None else q[0] for q in B]); val+=np.where(red>0,red*cap,red*low).sum(); print('checked',-math.exp(c0-g@np.array(x)+val),'largest residual on an unbounded variable %.1e'%max(abs(red[j]) if (B[j][1] is None and red[j]>0) or (B[j][0] is None and red[j]<0) else 0 for j in range(n)))
lb=-math.exp(c0-g@np.array(x)+val)*(1+1e-9)
print(rec('hhfair',lb,'numeric','hidden convexity: supporting-hyperplane LP at the optimum, bound re-evaluated from the multipliers',x=x))
EOF
.venv/bin/python hhfair.py 2>&1 | cut -c1-420
.venv/bin/python - <<'EOF' 2>&1 | cut -c1-300
from nl import *
P=read('like'); print([(P.lb[j],P.ub[j]) for j in range(9)],[(P.cl[k],P.J[k],P.cu[k]) for k in range(3)]); x=min((solx(P,d) for d in readsol('like').values()),key=lambda x:objective(P,x)); print('listed',objective(P,x),violation(P,x),x)
for e in (1e-2,1e-10,1e-50,1e-150):
    y=[.1,.45,.45,95.,130.,170.,e,20.,20.]; y=[.1,.45,.45,95.,150.,200.,e,30.,50.]; print('sigma',e,'objective',objective(P,y),'viol',violation(P,y))
EOF
