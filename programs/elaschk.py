"""elaschk.py : (1) every row and cone of the elastic relaxation, cuts included, holds at true voltage profiles; (2) a feasible grid gives violation bound 0; (3) angle limits read from the model"""
from elas import *; import re as _re
def ang_ok(P,K):
    L=collections.defaultdict(lambda:[-9e9,9e9]); vol=set(K.volt)
    for k in range(P.m):
        q=[(j,float(c)) for j,c in P.J[k].items() if c]; e=P.con[k]
        if len(q)==2 and all(j in vol for j,_ in q) and sorted(c for _,c in q)==[-1,1] and (not e or e[0]=='n'):
            c0=float(e[1]) if e else 0.; i=[j for j,c in q if c==1][0]; j=[j for j,c in q if c==-1][0]; a,b=P.cl[k]-c0,P.cu[k]-c0
            if i>j: i,j,a,b=j,i,-b,-a
            L[i,j]=[max(L[i,j][0],a),min(L[i,j][1],b)]
    return L
def lift(P,K,x,thv):
    X=np.zeros(K.n); X[:P.n]=x
    for b,w in K.bus.items(): X[w]=x[b]**2
    for (a,b),(r,q) in K.W.items(): X[r]=x[a]*x[b]*math.cos(thv[b]-thv[a]); X[q]=x[a]*x[b]*math.sin(thv[b]-thv[a])
    for i in K.bal:
        l,a,z=K.L[i]; s=[v for v in l if (v,) in K.obj]; r=a-sum(c*X[v] for v,c in l.items() if v not in s); X[s[0]],X[s[1]]=max(r,0),max(-r,0)
    return X
def thmap(P,K):
    from pf2 import texp; m={}; T=[texp(P.con[k],P) for k in range(P.m) if P.con[k] and P.con[k][0]!='n']; Q={}
    for p in T:
        for t in p:
            for a in t:
                if isinstance(a,tuple):
                    vs={v for v in t if not isinstance(v,tuple) and v not in set(P.int)}
                    for q in a[1:]: Q[q]=Q[q]&vs if q in Q else set(vs)
    for _ in range(50):
        one={next(iter(s)) for s in Q.values() if len(s)==1}
        for q in Q:
            if len(Q[q])>1: Q[q]=Q[q]-one
    return {next(iter(s)):q for q,s in Q.items()}
if __name__=='__main__':
    nm,NT,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); P,K=build(nm); A=ang_ok(P,K); print(nm,'angle-limited pairs',len(A),'lines',len(K.W),'ranges',{(round(a,6),round(b,6)) for a,b in A.values()}); tm=thmap(P,K); assert set(tm)==set(K.bus)
    assert {tuple(sorted((tm[a],tm[b]))) for a,b in K.W}==set(A); k=copy.copy(K); k.L=list(K.L); k.lo=list(K.lo); k.hi=list(K.hi); cuts(k,k.lo,k.hi); rng=np.random.default_rng(seed); worst=0.; wc=0.; pts=[]
    for z in readsol(nm).values(): x=np.array(solx(P,z)); pts.append((x,{b:x[tm[b]] for b in K.bus},violation(P,list(x))))
    G=nx.Graph(list(K.W)); nl=[(kk,next(j for j,c in P.J[kk].items() if c and j in K.pair)) for kk in range(P.m) if P.con[kk] and P.con[kk][0]!='n' and P.cl[kk]==P.cu[kk]]
    from nl import activity
    for t in range(NT):
        x=np.zeros(P.n); s=[.02,.13][t%2]; th={}; mode=t%3
        for b,w in K.bus.items(): a,h=math.sqrt(K.lo[w]),math.sqrt(K.hi[w]); u=rng.random(); u=u if mode==0 else (0. if u<.5 else 1.) if mode==1 else .1*u; x[b]=a+(h-a)*u; th[b]=float(rng.choice([-s,s]) if mode==1 else rng.uniform(-s,s)); x[tm[b]]=th[b]
        for kk,j in nl: x[j]=0.
        for kk,j in nl: x[j]=(P.cl[kk]-activity(P,kk,x))/float(P.J[kk][j])
        pts.append((x,th,None))
    for x,th,vi in pts:
        X=lift(P,K,x,th); bad=0; disc={v for vs,_ in K.disc for v in vs}
        for l,a,z in k.L:
            v=sum(c*X[j] for j,c in l.items()); e=max(a-v,v-z); worst=max(worst,e)
        for vs,i,j in k.cones: wc=max(wc,sum(X[v]**2 for v in vs)-X[i]*X[j])
        if vi is not None: print('listed point: violation %.1e, total imbalance %.2e'%(vi,sum(X[v[0]] for v in K.obj)))
    print('points',len(pts),'rows',len(k.L),'largest row violation %.2e'%worst,'largest cone violation %.2e'%wc)
    if len(sys.argv)>4: st,val,lb,xs,_=solve(K); print('bound on violation of this grid: %.6f checked %.6f'%(val,lb),st)
