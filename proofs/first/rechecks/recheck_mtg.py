"""multiplants_*: profit rate f = (sum rev*A - tank cost - c*sum A_p (T-tau_p)) / T.  Prove f <= F by showing max(profit - F*T) <= 0; rate variables of the demand and the cubic profit row disappear.  Solved by SCIP."""
import sys,re; from show import *; from ledger import rec; import numpy as np; from pyscipopt import Model,quicksum
nm=sys.argv[1]; TL=float(sys.argv[2]); rel=float(sys.argv[3]) if len(sys.argv)>3 else 8e-5; nz=lambda r:{j:c for j,c in r.items() if c}
P=read(nm); X=np.array(max([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else -1e99)); LB=objective(P,X); I=set(P.int); g=nz(P.g if isinstance(P.g,dict) else dict(enumerate(P.g))); assert len(g)==1 and P.sense=='max'; pv=next(iter(g)); assert g[pv]==1 and P.obj[0]=='n'
r0=[k for k in range(P.m) if P.con[k][0]!='n' and pv in map(int,re.findall(r'x(\d+)',s(P.con[k])))]; assert len(r0)==1; r0=r0[0]; e=s(P.con[r0]); T=int(re.match(r'\(\(x%d\*x(\d+)\)'%pv,e).group(1)); assert P.cl[r0]==P.cu[r0]==0
grp=re.findall(r'\(([\d.e-]+)\*\(\(\(x(\d+)\^2\)\*\(x(\d+)-x(\d+)\)\) \+ \(\(\(x(\d+)-x(\d+)\)\^2\)\*x(\d+)\)\)\)',e); grp=[(float(a),int(t),int(r),int(d)) for a,t,r,d,T2,t2,d2 in grp if int(T2)==T and t==t2 and d==d2]; assert len(grp)==e.count('^2')//2 and grp
dem={}; rate={}
for k in range(P.m):
    if P.con[k][0]=='n': continue
    q=s(P.con[k]); a=re.fullmatch(r'\(x(\d+)\*x(\d+)\)',q)
    if a and T in map(int,a.groups()): d=[int(z) for z in a.groups() if int(z)!=T][0]; r=nz(P.J[k]); assert P.cl[k]==P.cu[k]==0 and all(c==-1 for c in r.values()); dem[d]=(k,list(r))
    b=re.fullmatch(r'neg\(\(x(\d+)\*\(x(\d+)-x(\d+)\)\)\)',q)
    if b and P.cl[k]==P.cu[k]==0: r=nz(P.J[k]); assert all(c==1 for c in r.values()); rate[int(b.group(1))]=(k,int(b.group(2)),int(b.group(3)),list(r))
lins={frozenset(nz(P.J[k]).items()) for k in range(P.m) if P.con[k][0]=='n' and P.cl[k]==P.cu[k]==0}
for c,t,r,d in grp:                # tau = e-s of the consuming stage, and its amount equals the demanded amount
    k,en,st,A=rate[r]; assert set(A)==set(dem[d][1]); ok=frozenset({st:1.,en:-1.,t:1.}.items()) in lins; assert ok,(t,en,st)
others=[k for k in range(P.m) if k!=r0 and k not in [v[0] for v in dem.values()] and any(re.search(r'x%d(?!\d)'%d,s(P.con[k]) if P.con[k][0]!='n' else '') or d in nz(P.J[k]) for d in list(dem)+[pv])]; assert not others
F=LB*(1+rel); rv={j:-c for j,c in nz(P.J[r0]).items()}; h=lambda x:sum(c*x[j] for j,c in rv.items())-sum(c*sum(x[j] for j in dem[d][1])*(x[T]-x[t]) for c,t,r,d in grp)
print(nm,'listed',LB,'viol',violation(P,X),'products',len(grp),'identity error at listed point',h(X)/X[T]-LB,flush=True); assert abs(h(X)/X[T]-LB)<1e-5*LB
m=Model(nm); V=[]; inf=float('inf'); Tm=P.ub[T]
for j in range(P.n):
    lo,hi=P.lb[j],P.ub[j]
    if j in dem or j==pv: V.append(None); continue
    V.append(m.addVar('x%d'%j,'B' if j in I and (lo,hi)==(0,1) else 'I' if j in I else 'C',None if lo<-1e300 else lo,None if hi>1e300 else hi))
E=lambda t: V[t[1]] if t[0]=='v' else None
sub=[k for k in range(P.m) if k!=r0 and k not in [v[0] for v in dem.values()]]
for k in sub:
    L=quicksum(c*V[j] for j,c in nz(P.J[k]).items())
    if P.con[k][0]!='n': L=L+eval(re.sub(r'x(\d+)',r'V[\1]',s(P.con[k])).replace('^','**').replace('neg(','(-1)*('))
    if P.cl[k]==P.cu[k]: m.addCons(L==P.cl[k])
    else:
        if P.cl[k]>-1e300: m.addCons(L>=P.cl[k])
        if P.cu[k]<1e300: m.addCons(L<=P.cu[k])
obj=-F*V[T]+quicksum(c*V[j] for j,c in rv.items())
for c,t,r,d in grp:
    A=dem[d][1]; a=m.addVar('A%d'%d,'C',0,P.ub[d]*Tm if P.ub[d]<1e300 else None); m.addCons(a==quicksum(V[j] for j in A)); m.addCons(a>=P.lb[d]*V[T]); P.ub[d]<1e300 and m.addCons(a<=P.ub[d]*V[T]); z=m.addVar('h%d'%d,'C',0,None); w=m.addVar('w%d'%d,'C',0,Tm); m.addCons(w==V[T]-V[t]); m.addCons(z>=a*w); obj=obj-c*z
for r,(k,en,st,A) in rate.items(): 
    ub=P.ub[r] if P.ub[r]<1e300 else None
sc=1e-2; m.setObjective(sc*obj,'maximize'); m.setParam('limits/time',TL); m.setParam('limits/memory',6000); m.setParam('display/freq',2000); m.setParam('limits/dual',0.) if False else None
m.setObjlimit(-1e-6) if len(sys.argv)>4 else None
m.setLogfile('runs/recheck_%s_mplant.log'%nm); m.hideOutput(); m.optimize(); db=m.getDualbound()/sc; print('status',m.getStatus(),'max of profit - F*T <=',db,'nodes',m.getNTotalNodes(),'time %.0f'%m.getSolvingTime()); tl=P.lb[T]
ub=F if db<=0 or m.getStatus()=='infeasible' else F+db/tl; print('upper bound on rate',ub,'listed',LB,'rel',(ub-LB)/LB)
if m.getNSols(): b=m.getBestSol(); x=np.array([m.getSolVal(b,v) if v is not None else 0. for v in V]); print('best relaxation point rate',h(x)/x[T])
print('recheck only, nothing recorded')