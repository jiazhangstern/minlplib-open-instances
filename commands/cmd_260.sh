# recorded: waternd_blacksburg
cd . && perl -e 'alarm 30; exec @ARGV' .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *
r=rec('waternd_blacksburg',118250.9,'solver','Model rescaled (flows in L/s, head drop split per diameter, twelve fixed pipes kept): SCIP proves nothing costs less than 118250.9 for two random seeds (1,589 and 1,762 nodes), and an unrestricted run ends optimal at 118251.0932 (wbs.py). The earlier live bound 118222.772 is the cost of a listed design that breaks the speed limit of one pipe by 0.27 L/s once the hydraulics are solved to 40 digits (wbhyd.py); it passes only because the flow rows are tiny in the original units. Rests on SCIP tolerances.',primal=118251.0932); print(r['relgap'],r['closed'])
EOF
pkill -f "wb2.py"; cat > wur.py <<'EOF'
"""waterund*: original model plus redundant rows  C*(flow balance)=0 for every concentration C and every linear equality holding at least two flows that C multiplies.  usage: wur.py name cutoff(0=none) seconds seed [plain]"""
import sys; from wno import *; from pyscipopt import Model,quicksum
nm,cut,tl,seed=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); plain=len(sys.argv)>5; P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 9e9),float)
def quad(e):      # polynomial of degree 2 as {(i,j):c}
    o=e[0]
    if o=='n': return {():float(e[1])}
    if o=='v': return {(e[1],):1.}
    if o=='neg': return {t:-c for t,c in quad(e[1]).items()}
    if o in '+-' : 
        r={}
        for i,b in enumerate(e[1:]):
            for t,c in quad(b).items(): r[t]=r.get(t,0)+(c if o=='+' or i==0 else -c)
        return r
    if o=='*':
        r={():1.}
        for b in e[1:]: q=quad(b); r2={}; [r2.__setitem__(tuple(sorted(t+u)),r2.get(tuple(sorted(t+u)),0)+c*d) for t,c in r.items() for u,d in q.items()]; r=r2
        return r
    if o=='^' : assert float(e[2][1])==2; return quad(('*',e[1],e[1]))
    raise ValueError(o)
rows=[]; part={}
for k in range(P.m):
    q=quad(P.con[k]) if P.con[k] else {}
    for j,c in P.J[k].items():
        if c: q[(j,)]=q.get((j,),0)+float(c)
    c0=q.pop((),0.); q={t:c for t,c in q.items() if c}; assert all(len(t)<=2 for t in q); rows.append((q,P.cl[k]-c0,P.cu[k]-c0))
    for t in q:
        if len(t)==2: part.setdefault(t[0],set()).add(t[1]); part.setdefault(t[1],set()).add(t[0])
flows={j for q,l,u in rows if l==u and all(len(t)==1 for t in q) for (j,) in q}; conc=set(part)-flows; ext=[]
for C in sorted(conc):
    for q,l,u in rows:
        if l==u and all(len(t)==1 for t in q):
            fl={t[0] for t in q}
            if len(fl&part[C])>=2: e={tuple(sorted((C,)+t)):c for t,c in q.items()}; e[(C,)]=e.get((C,),0)-l; ext.append(({t:c for t,c in e.items() if c},0.,0.))
v=lambda q,x:sum(c*np.prod([x[j] for j in t]) for t,c in q.items()); print(nm,'flows',len(flows),'concentrations',len(conc),'added rows',len(ext),'listed',objective(P,X),'residual of added rows at the listed point %.1e'%max([abs(v(q,X))/(1+sum(abs(c*np.prod([X[j] for j in t])) for t,c in q.items())) for q,_,_ in ext] or [0]),flush=True)
m=Model(); inf=1e19; x=[m.addVar(lb=P.lb[j] if P.lb[j]>-inf else None,ub=P.ub[j] if P.ub[j]<inf else None,vtype='I' if j in set(P.int) else 'C',name='x%d'%j) for j in range(P.n)]
for q,l,u in rows+([] if plain else ext):
    e=quicksum(c*(x[t[0]] if len(t)==1 else x[t[0]]*x[t[1]]) for t,c in q.items())
    if l==u: m.addCons(e==l)
    else:
        if l>-inf: m.addCons(e>=l)
        if u<inf: m.addCons(e<=u)
og=P.g if isinstance(P.g,dict) else dict(enumerate(P.g)); oq=quad(P.obj) if P.obj else {}; assert all(len(t)==0 for t in oq); m.setObjective(quicksum(float(c)*x[j] for j,c in og.items() if c),'minimize' if P.sense=='min' else 'maximize')
if cut: m.setObjlimit(cut)
m.setParam('limits/time',tl); m.setParam('randomization/randomseedshift',seed); m.setParam('display/freq',5000); m.optimize(); print('RESULT',nm,'plain' if plain else 'with rows',m.getStatus(),'bound',m.getDualbound(),'cutoff',cut,'nodes',m.getNNodes(),flush=True)
EOF
for a in "waterund25 410.5945 85 1" "waterund25 410.5945 85 1 plain" "waterund27 556.6195 85 1" "waterund28 1811.989 85 1" "waterund36 662.7408 85 1"; do (perl -e 'alarm 112; exec @ARGV' .venv/bin/python wur.py ${=a} 2>&1 | grep -E "RESULT|added|rror|s\|" | (head -1; tail -2) | cut -c1-210) & done; wait
