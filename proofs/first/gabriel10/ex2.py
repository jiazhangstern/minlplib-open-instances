"""ex2.py SECONDS SEED WIDTH START.npy[,MORE.npy] E... [-R tanks]: flow model + lot counters, deliveries only from the tanks E (contents exact) ; warm start START; switches of arcs that do not touch E are free only within WIDTH periods of an arc of the start files (-1: free)
   -F : transfers from other tanks into E are allowed, with a free mixture of all components (then the dual bound is valid for the class "only E delivers")"""
import sys; av=sys.argv[:]; free='-F' in av; av=[a for a in av if a!='-F']; sys.argv=av
from lots import *; import pyscipopt as ps; from pyscipopt import quicksum
from exact import full
tl,seed,wd=float(av[1]),int(av[2]),int(av[3]); ST=[np.load(f) for f in av[4].split(',')]; ST=[{j:x_[ix[j]] for j in keep} if len(x_)==len(ix) else {j:x_[j] for j in keep} for x_ in ST]; E=set(map(int,av[5:]))
rows,ix2,lb,ub,cost,it,info=build(E); lb=lb.copy(); ub=ub.copy(); used={}
for V0 in ST:
    for f in own:
        if V0[f]>1e-6: used.setdefault(Nm[f][0],set()).add(Nm[f][1])
nfree=0
for f,o in own.items():
    a=[q_[0] for q_ in o if q_[2]>0]; b=[q_[0] for q_ in o if q_[2]<0]; n,t=Nm[f]; z=1.
    if a and b and b[0] in E and a[0] not in E and not free: z=0.
    if z and wd>=0 and not (set(a+b)&E) and not any(abs(t-s)<=wd for s in used.get(n,[])): z=0.
    if not z: ub[ix[f]]=0.; ub[ix[SW[f]]]=0.
    elif ub[ix[f]]>0: nfree+=1
m=ps.Model(); X=[m.addVar(lb=float(lb[i]),ub=float(ub[i]),vtype='B' if it[i] and ub[i]<=1 else 'I' if it[i] else 'C') for i in range(len(cost))]
for a,r,b in rows:
    if all(ub[ix2[j]]==0 for j in r): continue
    e=quicksum(v*X[ix2[j]] for j,v in r.items() if ub[ix2[j]]>0)
    if a==b: m.addCons(e==a)
    else:
        if b<1e19: m.addCons(e<=b)
        if a>-1e19: m.addCons(e>=a)
for j,i in ix2.items():
    if isinstance(j,tuple) and j[0]!='y': m.chgVarBranchPriority(X[i],100 if j[0]=='pre' else 50)
ns=len(q); p={}; W={}; act=[r for r in order if ti[root(r[0])[0]] in E]; cs=sorted({g.ci[r[5]] for r in g.nodes if r[2] and ti[r[0]] in E}|{5,7,10}) if not free else list(range(ns))
for z,L,c0,It,up,init,C in act: p[z]={i:m.addVar(lb=0,ub=1) for i in cs}; m.addCons(quicksum(p[z].values())==1)
def comp(f,z):
    if (f,z) not in W:
        w={i:m.addVar(lb=0,ub=float(P.ub[f])) for i in cs}; m.addCons(quicksum(w.values())==X[ix[f]]); W[f,z]=w
        if z in p:
            for i in cs: m.addCons(w[i]==p[z][i]*X[ix[f]])
    return W[f,z]
for z,L,c0,It,up,init,C in act:
    for i in cs:
        e=comp(It,z)[i]-(c0 if init and g.ci[init]==i else 0.)
        for f,(k,v) in up.items():
            if ub[ix[f]]==0: continue
            if k=='const': e=e+(L[f]*X[ix[f]] if g.ci[v]==i else 0.)
            else: e=e+L[f]*comp(f,v)[i]
        m.addCons(e==0)
for f in dl:
    if dl[f] in E:
        for z,kq,a,lo,hi in LIM[SW[f]]:
            v={i:a*q[i,kq] for i in cs}; B=X[ix[SW[f]]]; It_=nd[z][3]
            for lim_,sg in ((hi,1.),(lo,-1.)):
                if abs(lim_)<1e9:
                    M_=max(sg*(v[i]-lim_) for i in cs)
                    if M_>0: m.addCons(quicksum(sg*(v[i]-lim_)*p[z][i] for i in cs)<=M_*(1-B)); m.addCons(quicksum(sg*(v[i]-lim_)*comp(f,z)[i] for i in cs)<=0); m.addCons(quicksum(sg*(v[i]-lim_)*comp(It_,z)[i] for i in cs)<=2*M_*(1-B))
m.setObjective(quicksum(float(v)*X[i] for i,v in enumerate(cost) if v),'maximize')
def warm(V):
    st,_=simulate(V); s=m.createSol(); x={}
    for j in keep: x[j]=V[j]
    for f,b in SW.items(): x[b]=1. if x[f]>1e-9 else 0.
    Iv_={r[3] for r in g.nodes}
    for z,L,c0,It,up,init,C in g.nodes: x['y',z]=float(any(x[f]>1e-9 for f in L if L[f]<0 and f not in Iv_))
    for j,i in ix2.items():
        if j in x: m.setSolVal(s,X[i],x[j])
    for _,r,_ in rows:
        n_=[j for j in r if isinstance(j,tuple) and j[0]!='y']
        if n_: m.setSolVal(s,X[ix2[n_[0]]],-sum(v*x[j] for j,v in r.items() if j!=n_[0]))
    for z in p: [m.setSolVal(s,p[z][i],st[z][i]) for i in cs]
    for (f,z),w in W.items(): [m.setSolVal(s,w[i],st[z][i]*x[f]) for i in cs]
    return m.addSol(s,free=True)
for V0 in ST: print('start',sum(v*V0[j] for j,v in P.g.items() if v),'accepted',warm(V0))
for o,v in (('limits/time',tl),('randomization/randomseedshift',seed),('display/freq',2000),('limits/memory',3500.),('numerics/feastol',1e-8),('limits/gap',1e-5)): m.setParam(o,v)
class Sv(ps.Eventhdlr):
    def eventinit(s): s.model.catchEvent(ps.SCIP_EVENTTYPE.BESTSOLFOUND,s)
    def eventexit(s): s.model.dropEvent(ps.SCIP_EVENTTYPE.BESTSOLFOUND,s)
    def eventexec(s,ev):
        so=s.model.getBestSol(); V={j:so[X[ix[j]]] for j in keep}; x,bad=full(V); ob=objective(P,x); vi=violation(P,x)
        if vi<1e-6: np.save('../gab/best_%s.npy'%'_'.join(map(str,sorted(E))),x); print('   saved point',ob,vi,flush=True)
m.includeEventhdlr(Sv(),'save','')
if 'NOSUB' in os.environ:
    for h_ in ('subnlp','mpec','multistart','nlpdiving'): m.setParam('heuristics/%s/freq'%h_,-1)
print('free arcs',nfree,'components',cs,flush=True); m.optimize(); print('RESULT E',sorted(E),m.getStatus(),'primal',m.getPrimalbound(),'dual',m.getDualbound(),'valid for the class' if free and wd<0 else 'neighbourhood')
if m.getNSols():
    s=m.getBestSol(); V={j:s[X[ix[j]]] for j in keep}; x,bad=full(V); print('value',objective(P,x),'violation',violation(P,x)); fn='../gab/x_%s_%d_%.6f.npy'%('_'.join(map(str,sorted(E))),seed,objective(P,x)); np.save(fn,x); print('saved',fn)
