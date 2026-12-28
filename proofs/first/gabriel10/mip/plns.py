"""plns.py TAG SECONDS SEED K GRID PLAN.npy...: neighbourhood search in the linear exact model of phase.py, all connections allowed.  A plan is given by its switches; free: switches of random connections / periods / tanks; others fixed. accepts equal values"""
from phase import *
a=sys.argv; tag,tl,seed,K,GR=a[1],float(a[2]),int(a[3]),int(a[4]),int(a[5]); rng=np.random.default_rng(seed); t0=time.time(); m=build_phase(K,GR,None,None,must8=False); lb0,ub0=list(m.lb),list(m.ub); st=defaultdict(lambda:[0,0,0]); cur=[]
B=[f for f in SW if ub0[m.ix[SW[f]]]>0]; own_=[j for j in m.ix if isinstance(j,tuple) and j[0] in('s13','h','w','bD')]
def restrict(V,free):
    m.lb=list(lb0); m.ub=list(ub0); 
    for f in B:
        if f not in free: v=float(V[f]>1e-7); i=m.ix[SW[f]]; m.lb[i]=m.ub[i]=v
for f in a[6:]:
    V=pt(f); restrict(V,set()); r=m.solve(60,seed,1); print(os.path.basename(f),'in the model:',r[:3],flush=True)
    if r[3] is not None: cur.append((r[1],m.flows(r[3])))
best=max([c[0] for c in cur]+[0.]); k=0; names=sorted({NAME[f] for f in B}); fnb=OUT+'plns_%s.npy'%tag
while time.time()-t0<tl and cur:
    # exchange with the other searches
    for f in __import__('glob').glob(OUT+'plns_*.npy'):
        if rng.random()<.1:
            V=pt(f); v=total(V)
            if v>best-1e-9 and all(abs(v-c[0])>1e-9 or any((V[j]>1e-7)!=(c[1][j]>1e-7) for j in B) for c in cur): cur.append((v,V))
    cur.sort(key=lambda c:-c[0]); cur=cur[:12]; v0,V=cur[min(int(rng.exponential(2.5)),len(cur)-1)]; mode=['names','tanks','periods','shift','used'][rng.integers(5)]
    used=sorted({NAME[f] for f in B if V[f]>1e-7})
    if mode=='names': S=set(rng.choice(names,int(rng.integers(10,50)),replace=False))|set(rng.choice(used,min(len(used),int(rng.integers(4,12))),replace=False)); free={f for f in B if NAME[f] in S}
    elif mode=='tanks': S={'T%d'%z for z in rng.choice(NT,int(rng.integers(4,8)),replace=False)}|{'S5','S7','S10','D1','D2'}; free={f for f in B if fr[f] in S and to[f] in S}
    elif mode=='periods': l=int(rng.integers(4,9)); s=int(rng.integers(0,TT-l+1)); free={f for f in B if s<=PER[f]<s+l}
    elif mode=='shift': w=int(rng.integers(1,4)); on=defaultdict(set); [on[NAME[f]].add(PER[f]) for f in B if V[f]>1e-7]; free={f for f in B if any(abs(PER[f]-t)<=w for t in on.get(NAME[f],()))}
    else: S=set(used); free={f for f in B if NAME[f] in S and rng.random()<.8}
    restrict(V,free); m.row(v0-.12 if rng.random()<.3 else v0-1e-7,{j:float(v) for j,v in P.g.items() if v},1e30); r=m.solve(float(rng.choice([30,60,120])),int(rng.integers(1e6)),1); m.rows.pop(); k+=1; st[mode][0]+=1
    if r[3] is not None:
        F=m.flows(r[3]); st[mode][1]+=1
        if all(abs(r[1]-c[0])>1e-7 or any((F[j]>1e-7)!=(c[1][j]>1e-7) for j in B) for c in cur): cur.append((r[1],F))
        if r[1]>best+1e-6:
            best=r[1]; st[mode][2]+=1; np.save(fnb,np.array([F[j] for j in keep])); print(k,mode,'BEST %.6f'%best,'exact',max([float(b[3]) for b in simulate(F)[1]]+[0.]),keepbest(F,'plns')[0],'%.0fs'%(time.time()-t0),flush=True)
    if k%20==0: print(k,'best %.6f'%best,[round(c[0],4) for c in cur],{a_:tuple(b) for a_,b in st.items()},'%.0fs'%(time.time()-t0),flush=True)
