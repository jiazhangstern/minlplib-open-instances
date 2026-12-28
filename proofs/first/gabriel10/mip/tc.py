"""tc.py POOL PLAN.npy... : cuts from the contents of T8 / T13 (tank.py) at integral plans, moved to all periods; appended to POOL (pickle) after a test on all known points"""
from tank import *; import glob
fn=OUT+sys.argv[1]; pool=pickle.load(open(fn,'rb')) if os.path.exists(fn) else []; TK={}
def pt(f): x=np.load(f); return {j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)}
known=[lagcheck(None,pt(f))[0] for f in [OUT+'best_%s.npy'%NM]+glob.glob('../point_*.npy')]
def shift(T,v,d):
    ix_={n:k for k,n in enumerate(T.K)}; w=np.zeros(len(v))
    for k,n in enumerate(T.K):
        t=n[-1]-d; o=(*n[:-1],t); idle=ini[T.z][1] if n[0]=='I' else 0.
        if o in ix_: w[k]=v[ix_[o]]
        elif t<0 or n[0] not in('I','ci','co'): w[k]=idle
        else: l=[u for u in range(TT) if (*n[:-1],u) in ix_]; w[k]=v[ix_[(*n[:-1],l[-1])]] if t>l[-1] else idle
    return w
for f in sys.argv[2:]:
    V=pt(f); X,_=lagcheck(None,V); idn={j:j for j in X}; dls=sorted({dl[a] for a in dl if V[a]>1e-7}); print(os.path.basename(f),'value %.4f'%total(V),[b for b in simulate(V)[1] if b[3]>1e-6])
    for z in dls:
        T=TK.setdefault(z,None) or Tank(z); TK[z]=T; v=T.value(X,idn); r=T.separate(v); print('  T%d distance'%z,None if r is None else round(r[0],5))
        if r is None or r[0]<1e-4: continue
        n0=len(pool)
        for d in range(-8,9):
            r=T.deep(shift(T,v,d))
            if r is None or r[0]<1e-4: continue
            c=T.cut(r[1],r[2]); bad=[k for k,Y in enumerate(known) if sum(w*Y[j] for j,w in c[1].items())>c[2]+1e-6]
            if bad: print('   cut violated by known points',bad); continue
            pool.append(c)
        print('   new cuts',len(pool)-n0,flush=True)
pickle.dump(pool,open(fn,'wb')); print('pool',len(pool))
