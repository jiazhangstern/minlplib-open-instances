"""multiplants_stg*: rate f defined by f*T + N(x) + lin(x) = 0.  For a target F, prove max(-N-lin - F*T) <= 0 over the remaining rows (x/T replaced by a rate variable q, q*T=x)."""
import sys,re; from show import *; from pyscipopt import Model,quicksum
nm=sys.argv[1]; TL=float(sys.argv[2]); F=float(sys.argv[3]); cost=int(sys.argv[4]) if len(sys.argv)>4 else 1
P=read(nm); X=max([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else -1e99); LB=objective(P,X); og={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert P.sense=='max' and len(og)==1; pv=next(iter(og)); assert og[pv]==1
r0=0; e=P.con[0]; assert e[0]=='+' and e[1][0]=='*' and ('v',pv) in e[1][1:] and P.cl[0]==P.cu[0]==0 and not P.J[0].get(pv); T=[a[1] for a in e[1][1:] if a!=('v',pv)][0]
def uses(t,j): return t==('v',j) or any(isinstance(b,tuple) and uses(b,j) for b in t[1:])
assert not any(uses(b,pv) for b in e[2:]) and not any(P.con[k] and uses(P.con[k],pv) or P.J[k].get(pv) for k in range(1,P.m)); assert P.lb[T]>0
m=Model(nm); inf=float('inf'); I=set(P.int); V=[None if j==pv else m.addVar(P.vn[j],'B' if j in I and (P.lb[j],P.ub[j])==(0,1) else 'I' if j in I else 'C',None if P.lb[j]<-1e300 else P.lb[j],None if P.ub[j]>1e300 else P.ub[j]) for j in range(P.n)]; q={}
def ex(t):
    o=t[0]
    if o=='n': return float(t[1])
    if o=='v': return V[t[1]] if t[1]<P.n else ex(P.ce[t[1]-P.n])
    if o=='/' and t[2]==('v',T) and t[1][0]=='v':
        a=t[1][1]
        if a not in q: q[a]=m.addVar('q%d'%a,'C',0 if P.lb[a]>=0 else None,P.ub[a]/P.lb[T] if P.ub[a]<1e300 else None); m.addCons(q[a]*V[T]==V[a])
        return q[a]
    a=[ex(b) for b in t[1:]]
    if o=='+': return quicksum(a)
    if o=='-': return a[0]-a[1]
    if o=='*': return a[0]*a[1]
    if o=='neg': return -a[0]
    raise ValueError(o)
for k in range(1,P.m):
    if not cost and P.con[k] and P.con[k][0]!='n': continue            # pure MILP relaxation
    x=quicksum(float(c)*V[j] for j,c in P.J[k].items() if c)
    if P.con[k]: x=x+ex(P.con[k])
    if P.cl[k]==P.cu[k]: m.addCons(x==P.cl[k])
    else:
        if P.cl[k]>-1e300: m.addCons(x>=P.cl[k])
        if P.cu[k]<1e300: m.addCons(x<=P.cu[k])
N=evalN=None; lin={j:float(c) for j,c in P.J[0].items() if c}
def val(t,x):
    o=t[0]
    if o=='n': return float(t[1])
    if o=='v': return x[t[1]] if t[1]<P.n else val(P.ce[t[1]-P.n],x)
    a=[val(b,x) for b in t[1:]]; return sum(a) if o=='+' else a[0]-a[1] if o=='-' else a[0]*a[1] if o=='*' else a[0]/a[1] if o=='/' else -a[0]
inv=sum(val(b,X) for b in e[2:]); print(nm,'listed',LB,'cycle',X[T],'inventory cost share of rate',inv/X[T],'identity',-(inv+sum(c*X[j] for j,c in lin.items()))/X[T]-LB,flush=True)
z=m.addVar('inv','C',0,None); sc=1e-3
if cost: m.addCons(sc*z>=sc*quicksum(ex(b) for b in e[2:]))
m.setObjective(sc*(-z-quicksum(c*V[j] for j,c in lin.items())-F*V[T]),'maximize'); m.setParam('limits/time',TL); m.setParam('limits/memory',5000); m.setLogfile('runs/mstg_%s.log'%nm); m.hideOutput(); m.optimize(); db=m.getDualbound()/sc; ub=F if db<=0 else F+db/P.lb[T]
print('status',m.getStatus(),'max(profit-F T) <=',db,'primal',m.getPrimalbound()/sc if m.getNSols() else None,'nodes',m.getNTotalNodes(),'%.0fs'%m.getSolvingTime(),'| F',F,'-> upper bound on the rate',ub)
