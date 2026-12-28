"""pts09.py K: feasible plans with deliveries from tanks (SCIP with exact contents on random sets of arcs, short) satisfy the merged model with the same value"""
from repair import *; from merged import *; import repair as rp_; rp_.keepbest=lambda *a: None      # disturbed prices: never store a point here
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 7); x0=np.load(OUT+'best_%s.npy'%NM); V0={j:float(x0[j]) for j in keep}; IN=set(range(NT)); 
for k in range(int(sys.argv[1])):
    ex=[int(f) for f in rng.choice(list(SW),30,replace=False)]; g0=dict(P.g); P.g={j:v*(1+.5*rng.normal()) for j,v in g0.items()}      # disturbed prices give other plans
    r=repair([V0],0,25,int(rng.integers(1e6)),extra=ex,warm=[V0]); P.g=g0
    if r[3] is None: print(k,'no plan'); continue
    V=dict(r[3])
    for f in SW: V[f]=0. if V[f]<1e-9 else V[f]
    x,bad=full(V); m=merged(IN,IN); X,_=lagcheck(None,V); withu(X)
    for j,w in X.items():
        if j in m.ix: i=m.ix[j]; l,u=m.lb[i],m.ub[i]; m.lb[i]=max(l,w-1e-6); m.ub[i]=max(m.lb[i],min(u,w+1e-6))
    s=m.solve(200,lp=True,presolve='off'); print(k,'violation %.1e value %.5f'%(violation(P,x),objective(P,x)),'tank deliveries',len([b for b in bad if b[2]>1e-6]),'model',s[0],'%.5f'%s[1],flush=True)
