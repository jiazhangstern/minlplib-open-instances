"""rloop.py TAG TOTAL MIPTIME SEED TARGET PLAN.npy... : only connections used by the plans (+ env MORE=n random others); merged model + pool of tank cuts tcpool.pkl; every relaxed plan is tested (exact simulation), cut off by tank cuts at all periods, and repaired by SCIP with fixed connections and periods"""
from cell import *; from tank import *; import glob; import repair as RP
tag,TL,TM,seed,TG=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); IN={int(v) for v in os.environ.get('IN','8,13').split(',')}; t0=time.time(); fn=OUT+'tc10.pkl'; rng=np.random.default_rng(seed); os.environ['ALLT']='1'
def pt(f): x=np.load(f); return {j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)}
known=[lagcheck(None,pt(f))[0] for f in [OUT+'best_%s.npy'%NM]+glob.glob('../point_*.npy')]
ARCS=set()
for f in sys.argv[6:]:
    V=pt(f); ARCS|={NAME[a] for a in SW if V[a]>1e-6}
R=[n for n in ARC if n not in ARCS and not(DST[n][0]=='D' and SRC[n][0]=='T')]; ARCS|=set(rng.choice(R,min(len(R),int(os.environ.get('MORE','0'))),replace=False)); print(tag,'connections',len(ARCS),flush=True)
def shift(T,v,d):
    ix_={n:k for k,n in enumerate(T.K)}; w=np.zeros(len(v))
    for k,n in enumerate(T.K):
        t=n[-1]-d; o=(*n[:-1],t); idle=ini[T.z][1] if n[0]=='I' else 0.
        if o in ix_: w[k]=v[ix_[o]]
        elif t<0 or n[0] not in('I','ci','co'): w[k]=idle
        else: l=[u for u in range(TT) if (*n[:-1],u) in ix_]; w[k]=v[ix_[(*n[:-1],l[-1])]] if t>l[-1] else idle
    return w
TK={}; NG=[]
def tcuts(V,SH=range(-6,7)):
    X,_=lagcheck(None,V); idn={j:j for j in X}; new=[]; ds=[]
    for z in sorted({dl[a] for a in dl if V[a]>1e-7}):
        if z not in TK: TK[z]=Tank(z)
        T=TK[z]; v=T.value(X,idn); r=T.separate(v); ds.append((z,None if r is None else round(r[0],4)))
        if r is None or r[0]<1e-4: continue
        for g_ in (T.deep,T.separate):
            for d in SH:
                r=g_(shift(T,v,d))
                if r is None or r[0]<1e-4: continue
                c=T.cut(r[1],r[2])
                if any(sum(w*Y[j] for j,w in c[1].items())>c[2]+1e-6 for Y in known): print('   cut violated by a known point, dropped'); continue
                new.append(c)
    return new,ds
IN_=[n for n in ARC if not(n[0]=='T' and DST[n][0]=='D' and int(SRC[n][1:]) not in IN)]; k=0
while time.time()-t0<TL:
    pool=pickle.load(open(fn,'rb')) if os.path.exists(fn) else []
    rows=[(0,{('N',n):1.},0) for n in IN_ if n not in ARCS]
    import cell as C_
    _m=C_.merged; C_.merged=lambda *a,**kw:(lambda m:(setattr(m,'rows',m.rows+pool+NG),m)[1])(_m(*a,**kw))
    r=run('rl_'+tag,TM,seed+k,1,IN,{int(v) for v in os.environ.get('CE','').split(',') if v},[{(8,'D1'),(8,'D2')}] if 8 in IN and 'NO8' not in os.environ else [],TG,rows,rounds=6,quiet=True); C_.merged=_m; k+=1
    print(k,r[0],'value',r[1],'bound %.6f'%r[2],'nodes',r[3],'pool',len(pool),'%.0fs'%(time.time()-t0),flush=True)
    if r[6] is None: break
    F=r[7].flows(r[6]); np.save(OUT+'rl_%s.npy'%tag,np.array([F[j] for j in keep])); st,bad=simulate(F); bad=[b for b in bad if b[3]>1e-6]
    if not bad: print('   FEASIBLE',keepbest(F,tag),flush=True); TG=max(TG,total(F)+1e-3); continue
    rp=RP.repair([F],0,100,1); print('   violated',[(b[0],b[1],b[2],float(b[3])) for b in bad],'| repaired',rp[:3],flush=True)
    new,ds=tcuts(F); print('   distances',ds,'new cuts',len(new),flush=True)
    if new: pool=pickle.load(open(fn,'rb'))+new; pickle.dump(pool,open(fn+tag,'wb')); os.replace(fn+tag,fn)
    else:
        show(F); np.save(OUT+'rl_%s_%d.npy'%(tag,k),np.array([F[j] for j in keep])); on=[SW[f] for f in SW if F[f]>1e-7]; NG.append((-1e30,{b:1. for b in on},len(on)-1.)); print('   envelopes accept the plan: pattern excluded (search only, not for proofs)',len(NG),flush=True)
