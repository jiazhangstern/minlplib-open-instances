"""lns.py SECONDS SEED: random neighbourhoods around the best point (and earlier good points): arcs in use at all periods within WIDTH + random other arcs; exact contents, SCIP"""
from repair import *
T=float(sys.argv[1]); rng=np.random.default_rng(int(sys.argv[2])); t0=time.time(); fn=OUT+'best_%s.npy'%NM; names=sorted(set(NAME.values())); arcs=defaultdict(list); st=defaultdict(lambda:[0,0.]); k=0
for f in SW: arcs[NAME[f]].append(f)
pool=[]
while time.time()-t0<T:
    x=np.load(fn); best=objective(P,x); V={j:float(x[j]) for j in keep}; mode=['names','tanks','periods','drop','net'][rng.integers(5)]; wd=int(rng.integers(0,3)); n=int(rng.integers(6,40)); ex=[]; pl=[V]
    if mode=='names': ex=[f for a in rng.choice(names,min(n,len(names)),replace=False) for f in arcs[a]]
    elif mode=='tanks': S={'T%d'%z for z in rng.choice(NT,min(NT,int(rng.integers(2,6))),replace=False)}|set(CN); ex=[f for f in SW if fr[f] in S and to[f] in S]; ex=list(rng.choice(ex,min(len(ex),220),replace=False)); wd=min(wd,1)
    elif mode=='periods': NP=1+max(PER.values()); a=int(rng.integers(0,NP)); ex=[f for f in SW if PER[f]==a]; ex=list(rng.choice(ex,min(len(ex),160),replace=False)); wd=min(wd,1)
    elif mode=='drop': ex=list(rng.choice(list(SW),160,replace=False)); wd=1
    else: wd=int(rng.integers(1,4)); ex=[f for a in rng.choice(names,8,replace=False) for f in arcs[a]]
    try: r=repair(pl,wd,float(rng.choice([30,60,120])),int(rng.integers(1e6)),warm=[V],extra=[int(f) for f in ex],cutoff=None)
    except Exception as e: print('error',e,flush=True); continue
    k+=1; now=objective(P,np.load(fn)); st[mode][0]+=1; st[mode][1]+=now-best
    if now>best+1e-7 or k%20==0: print(k,mode,wd,'arcs',r[4][0],r[0],'best %.6f'%now,{a:(b[0],round(b[1],4)) for a,b in st.items()},'%.0fs'%(time.time()-t0),flush=True)
