"""rnd09.py: random feasible plans (random switches, exact contents by simulation) lie in the merged model with the same value"""
from merged import *; rng=np.random.default_rng(5); n=0; base_=np.load(OUT+'best_%s.npy'%NM); IN=set(range(NT)); CE=set(range(NT)); m0=merged(IN,CE); lb0,ub0=list(m0.lb),list(m0.ub); inv0=list(m0.c)
import pyscipopt
while n<int(sys.argv[1]):
    # random linear objective on the flows, only flows (no deliveries of tanks): every such plan is feasible for any contents
    m=flowmodel(set()); m.c=[0.]*len(m.c)
    for f in SW: m.c[m.ix[f]]=float(rng.normal()); m.c[m.ix[SW[f]]]=-float(rng.random())
    r=m.solve(20,int(rng.integers(1000)),1); V=m.flows(r[3]); 
    for f in SW: V[f]=0. if V[f]<1e-9 else V[f]
    x,bad=full(V); v=violation(P,x); val=objective(P,x)
    # contents make some tanks deliverable: add nothing, only compare
    X,_=lagcheck(None,V); withu(X); m0.lb=list(lb0); m0.ub=list(ub0)
    for j,w in X.items():
        if j in m0.ix: i=m0.ix[j]; m0.lb[i]=max(lb0[i],w-1e-7); m0.ub[i]=max(m0.lb[i],min(ub0[i],w+1e-7))
    s=m0.solve(200,lp=True,presolve='off'); n+=1; print(n,'violation %.1e value %.5f'%(v,val),'model',s[0],'%.5f'%s[1],flush=True)
