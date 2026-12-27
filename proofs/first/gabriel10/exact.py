"""exact.py SECONDS SEED WIDTH START.npy E...: deliveries only from the tanks E, whose contents are modelled exactly (component flows); no transfer from a tank outside E into E.
   WIDTH >= 0: binaries free only within WIDTH periods of an arc used in START (and all arcs of the tanks E); -1: all free.  Prints the value and writes the point of the original model."""
from sim import *; import pyscipopt as ps; from pyscipopt import quicksum
from show import *
def full(V):
    """values of all variables of the original model from the flows and binaries"""
    st,bad=simulate(V); x=np.zeros(P.n); 
    for j in keep: x[j]=V[j]
    for f,b in SW.items(): x[b]=1. if x[f]>1e-9 else 0.; x[f]=x[f] if x[f]>1e-9 else 0.
    for z,L,c0,It,up,init,C in order:
        for k,c in enumerate(C): x[c]=min(max(st[z]@q[:,k],P.lb[c]),P.ub[c])
    return x,bad
if __name__=='__main__':
    _,_,_,rows,lb,ub,cost,it=M
    tl,seed,wd=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); xs=np.load(sys.argv[4]); V0={j:xs[ix[j]] for j in keep} if len(xs)==len(ix) else {j:xs[j] for j in keep}; E=set(map(int,sys.argv[5:])); ub=ub.copy(); used={}
    for f in own:
        if V0[f]>1e-6: used.setdefault(Nm[f][0],[]).append(Nm[f][1])
    nfree=0
    for f,o in own.items():
        fr=[t for t,_,s,_ in [(*q_,0) for q_ in o] if q_[2]>0] if False else None; a=[q_[0] for q_ in o if q_[2]>0]; b=[q_[0] for q_ in o if q_[2]<0]; n,t=Nm[f]; z=1.
        if a and not b and a[0] not in E: z=0.
        if a and b and b[0] in E and a[0] not in E: z=0.
        if z and wd>=0 and not (set(a+b)&E) and not any(abs(t-s)<=wd for s in used.get(n,[])): z=0.
        if not z: ub[ix[f]]=0.; ub[ix[SW[f]]]=0.
        else: nfree+=1
    m=ps.Model(); X=[m.addVar(lb=float(lb[i]),ub=float(ub[i]),vtype='B' if it[i] else 'C') for i in range(len(cost))]
    for a,r,b in rows:
        e=quicksum(v*X[ix[j]] for j,v in r.items() if ub[ix[j]]>0)
        if all(ub[ix[j]]==0 for j in r): assert a<=1e-9 and b>=-1e-9; continue
        if a==b: m.addCons(e==a)
        else:
            if b<1e19: m.addCons(e<=b)
            if a>-1e19: m.addCons(e>=a)
    ns=len(q); p={}; W={}; act=[r for r in order if root(r[0])[0] in Z and ti[root(r[0])[0]] in E]
    poss={}                    # components that can reach the tanks E
    cs={g.ci[r[5]] for r in g.nodes if r[2] and ti[r[0]] in E}|{i for i in range(ns) if i in (5,7,10)}; cs=sorted(cs)
    for z,L,c0,It,up,init,C in act: p[z]={i:m.addVar(lb=0,ub=1) for i in cs}; m.addCons(quicksum(p[z].values())==1)
    def comp(f,z):
        if (f,z) not in W:
            w={i:m.addVar(lb=0,ub=float(P.ub[f])) for i in cs}; m.addCons(quicksum(w.values())==X[ix[f]]); W[f,z]=w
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
                v={i:a*q[i,kq] for i in cs}; B=X[ix[SW[f]]]
                if hi<1e9: M=max(v.values()); (M>hi) and (m.addCons(quicksum(v[i]*p[z][i] for i in cs)<=hi+(M-hi)*(1-B)),m.addCons(quicksum((v[i]-hi)*comp(f,z)[i] for i in cs)<=0))
                if lo>-1e9: M=min(v.values()); (M<lo) and (m.addCons(quicksum(v[i]*p[z][i] for i in cs)>=lo+(M-lo)*(1-B)),m.addCons(quicksum((v[i]-lo)*comp(f,z)[i] for i in cs)>=0))
    m.setObjective(quicksum(float(v)*X[i] for i,v in enumerate(cost) if v),'maximize'); m.setParam('limits/time',tl); m.setParam('randomization/randomseedshift',seed); m.setParam('display/freq',2000); m.setParam('limits/memory',3500.); m.setParam('numerics/feastol',1e-8); print('free arcs',nfree,'components',cs,flush=True); m.optimize()
    print('RESULT E',sorted(E),m.getStatus(),'primal',m.getPrimalbound(),'dual',m.getDualbound())
    if m.getNSols():
        for s in m.getSols()[:3]:
            V={j:s[X[ix[j]]] for j in keep}; x,bad=full(V); print('value',objective(P,x),'violation',violation(P,x),'worst limit',max([b[2] for b in bad] or [0]))
        s=m.getBestSol(); V={j:s[X[ix[j]]] for j in keep}; x,bad=full(V); fn='../gab/e_%s_%d.npy'%('_'.join(map(str,sorted(E))),seed); np.save(fn,x); print('saved',fn)
