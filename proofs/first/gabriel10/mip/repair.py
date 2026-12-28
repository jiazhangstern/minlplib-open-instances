"""repair.py SECONDS SEED WIDTH PLAN.npy...: exact contents (bilinear), arcs only within WIDTH periods of an arc of one of the plans; SCIP.  Plans: point of the original model or flows"""
from gbm import *; import pyscipopt as ps; from pyscipopt import quicksum
def load(fn):
    x=np.load(fn)
    if len(x)==P.n: return {j:float(x[j]) for j in keep}
    return {j:float(x[i]) for i,j in enumerate(keep)}
def repair(plans,wd,tl,seed=1,warm=(),quiet=True,cutoff=None,extra=None,nosub=True):
    used=defaultdict(set)
    for V in plans:
        for f in SW:
            if V[f]>1e-6: used[NAME[f]].add(PER[f])
    on=[f for f in SW if any(abs(PER[f]-t)<=wd for t in used.get(NAME[f],()))]; on+=[f for f in (extra or []) if f not in on]; on=set(on); m=ps.Model(); X={}
    for j in keep:
        if j in SW or j in set(SW.values()): continue
        X[j]=m.addVar(lb=float(P.lb[j]),ub=float(P.ub[j]))
    for f in on: X[f]=m.addVar(lb=0,ub=float(P.ub[f])); X[SW[f]]=m.addVar(vtype='B')
    for z in nd: X['y',z]=m.addVar(vtype='B')
    for a,r,b in base:
        d={j:v for j,v in r.items() if j in X}
        if not d: assert a<=1e-9 and b>=-1e-9; continue
        e=quicksum(v*X[j] for j,v in d.items()); 
        if a==b: m.addCons(e==a)
        else: m.addCons(e<=b)
    # tanks whose contents matter: those that deliver, and those that feed them
    need={dl[f] for f in on if f in dl}; ch=True
    while ch:
        ch=False
        for f in on:
            if fr[f][0]=='T' and to[f][0]=='T' and int(to[f][1:]) in need and int(fr[f][1:]) not in need: need.add(int(fr[f][1:])); ch=True
    cs=sorted({ini[z][0] for z in need}|set(SUP)); act=[r for r in order if TP[r[0]][0] in need]; p={}; W={}
    for z,*_ in act: p[z]={i:m.addVar(lb=0,ub=1) for i in cs}; m.addCons(quicksum(p[z].values())==1)
    def comp(f,z):
        if (f,z) not in W:
            w={i:m.addVar(lb=0,ub=float(P.ub[f])) for i in cs}; W[f,z]=w; m.addCons(quicksum(w.values())==X[f])
            for i in cs: m.addCons(w[i]==p[z][i]*X[f])
        return W[f,z]
    for z,L,c0,It,up,init,C in act:
        for i in cs:
            if prev[z] is None: v=float(g.ci[init]==i); m.addCons(p[z][i]-v<=X['y',z]); m.addCons(p[z][i]-v>=-X['y',z])
            else: m.addCons(p[z][i]-p[prev[z]][i]<=X['y',z]); m.addCons(p[z][i]-p[prev[z]][i]>=-X['y',z])
            e=comp(It,z)[i]-(c0 if init and g.ci[init]==i else 0.)
            for f,(k,v) in up.items():
                if f not in X: continue
                if k=='const': e=e+(L[f]*X[f] if g.ci[v]==i else 0.)
                else: e=e+L[f]*comp(f,v)[i]
            m.addCons(e==0)
    for f in on:
        if f in dl:
            for z,kq,a,lim in LIM[SW[f]]:
                w={i:a*q[i,kq]-lim for i in cs}; M_=max(w.values())
                if M_>1e-12: m.addCons(quicksum(v*p[z][i] for i,v in w.items())<=M_*(1-X[SW[f]])); m.addCons(quicksum(v*comp(f,z)[i] for i,v in w.items())<=0); m.addCons(quicksum(v*comp(nd[z][3],z)[i] for i,v in w.items())<=2*M_*(1-X[SW[f]]))
    m.setObjective(quicksum(float(v)*X[j] for j,v in P.g.items() if v and j in X),'maximize'); acc=[]
    for V in warm:
        if any(V[f]>1e-9 and f not in on for f in SW): acc.append(None); continue
        st,_=simulate(V); s=m.createSol()
        for j in X:
            if isinstance(j,tuple): z=j[1]; m.setSolVal(s,X[j],float(any(V[f]>1e-9 for f in nd[z][1] if nd[z][1][f]<0 and f not in Iv)))
            else: m.setSolVal(s,X[j],V[j])
        for f in on: m.setSolVal(s,X[SW[f]],float(V[f]>1e-9))
        for z in p: [m.setSolVal(s,p[z][i],st[z][i]) for i in cs]
        for (f,z),w in W.items(): [m.setSolVal(s,w[i],st[z][i]*V[f]) for i in cs]
        acc.append(m.addSol(s,free=True))
    class Sv(ps.Eventhdlr):
        def eventinit(s): s.model.catchEvent(ps.SCIP_EVENTTYPE.BESTSOLFOUND,s)
        def eventexit(s): s.model.dropEvent(ps.SCIP_EVENTTYPE.BESTSOLFOUND,s)
        def eventexec(s,ev): so=s.model.getBestSol(); keepbest({j:(so[X[j]] if j in X else 0.) for j in keep},'repair')
    m.includeEventhdlr(Sv(),'save','')
    if nosub:
        for h_ in ('subnlp','mpec','multistart','nlpdiving'): m.setParam('heuristics/%s/freq'%h_,-1)
    if quiet: m.hideOutput()
    for o,v in (('limits/time',tl),('randomization/randomseedshift',seed),('limits/memory',3000.),('numerics/feastol',1e-8),('limits/gap',1e-5),('display/freq',5000)): m.setParam(o,v)
    if cutoff is not None: m.setObjlimit(cutoff)
    m.optimize(); so=m.getBestSol() if m.getNSols() else None; return m.getStatus(),(m.getPrimalbound() if so is not None else None),m.getDualbound(),({j:(so[X[j]] if j in X else 0.) for j in keep} if so is not None else None),(len(on),sorted(need),len(cs),acc)
if __name__=='__main__':
    pl=[load(f) for f in sys.argv[4:]]; r=repair(pl,int(sys.argv[3]),float(sys.argv[1]),int(sys.argv[2]),warm=pl); print('RESULT',r[:3],r[4])
    if r[3]: show(r[3])
