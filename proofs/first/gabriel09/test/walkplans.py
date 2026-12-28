"""walkplans.py SEED COUNT MOVES OUT.npz START.npz|START.npy ...: many different feasible plans by random walks, for testcuts.py.
 Every move changes one or two flows (more or less of a flow, the same amount in another period, a new flow into a tank and later out of it), as far as inventories, tank modes and quality limits allow; often exactly up to the limit, so that cuts become tight.
 Inventories follow from the flows (balance rows of the file).  Every plan is checked at the end with violation() on the original model (<= 1e-9)."""
import os; os.environ.setdefault('NM','gabriel09'); from fd import *; import scipy.sparse as sp, scipy.sparse.linalg as sl
a=sys.argv; rng=np.random.default_rng(int(a[1])); NP,MV=int(a[2]),int(a[3]); T0=time.time(); S=[]
for f in a[5:]:
    if f.endswith('.npz'): S+=[{j:float(x[i]) for i,j in enumerate(keep)} for x in np.load(f)['plans']]
    else: x=np.load(f); S.append({j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)})
F=sorted(SW); fi={f:k for k,f in enumerate(F)}; SWB=set(SW.values()); INV=[j for j in keep if j not in SW and j not in SWB]; ii={j:k for k,j in enumerate(INV)}; EQ=[r for r in base if r[0]==r[2]]; assert len(EQ)==len(INV)
rows=[(k,ii[j],v) for k,(c,r,_) in enumerate(EQ) for j,v in r.items() if j in ii]; rf=[(k,fi[j],v) for k,(c,r,_) in enumerate(EQ) for j,v in r.items() if j in fi]; mat=lambda t,n:sp.csc_matrix(([v for *_,v in t],([k for k,*_ in t],[i for _,i,_ in t])),shape=(len(EQ),n))
LU=sl.splu(mat(rows,len(INV))); c_=np.array([r[0] for r in EQ],float); G_=sp.csc_matrix(np.round(-LU.solve(mat(rf,len(F)).toarray()),12)); lo=np.array([float(P.lb[j]) for j in INV]); hi=np.array([float(P.ub[j]) for j in INV]); inv=lambda x:LU.solve(c_-mat(rf,len(F))@x)
SRC_={f:fr[f] for f in F}; DST_={f:to[f] for f in F}; inn=defaultdict(list); outt=defaultdict(list)
for f in F:
    if DST_[f][0]=='T': inn[DST_[f],PER[f]].append(fi[f])
    if SRC_[f][0]=='T': outt[SRC_[f],PER[f]].append(fi[f])
def modes(x,f):
    """may flow f be used together with the others (a tank does not receive and send in one period)?"""
    t=PER[f]; return not(DST_[f][0]=='T' and (x[outt[DST_[f],t]]>1e-9).any()) and not(SRC_[f][0]=='T' and (x[inn[SRC_[f],t]]>1e-9).any())
def worst(x,I):
    V={f:float(v) for f,v in zip(F,x)}; V.update(zip(INV,map(float,I))); st,_=simulate(V); return max([-1.]+[max([-1.]+[a_*(st[z]@q[:,kq])-lim for z,kq,a_,lim in LIM[SW[f]]]) for f in dl if V[f]>1e-9])
def step(I,d):
    """largest s with lo <= I + s d <= hi"""
    s=1e9
    for k in np.nonzero(np.abs(d)>1e-12)[0]: s=min(s,((hi[k] if d[k]>0 else lo[k])-I[k])/d[k])
    return s
WANT=set(os.environ['WANT'].split(',')) if 'WANT' in os.environ else None      # only plans of these classes (classes.py); start plans: those where tank 8 and a tank of ORD deliver
def cls_(V): return K_.class_of({dl[f] for f in dl if V[f]>1e-7},sum(V[f]>1e-7 for f in arc['S10>T8'].values()))
if WANT: ks={w.split('n')[0] for w in WANT}; S=[V for V in S if cls_(V).split('n')[0] in ks]; print('start plans',Counter(map(cls_,S)),flush=True)
AR=sorted(arc); DLV=[n for n in AR if n[0]=='T' and DST_[next(iter(arc[n].values()))][0]=='D']; TT_=[n for n in AR if n[0]=='T' and n not in DLV]; ST_=[n for n in AR if n[0]=='S' and '>T' in n]; out=[]; kind=[]; acc=Counter(); tried=Counter()
while len(out)<NP:
    V=S[int(rng.integers(len(S)))]; x=np.array([V[f] if V[f]>1e-7 else 0. for f in F]); I=inv(x); tilt=str(rng.choice(['any','deliver','sendfirst','chain'])); zs=[int(rng.integers(NT)),int(rng.integers(NT))]
    if (I<lo-1e-9).any() or (I>hi+1e-9).any(): continue
    x0=x.copy()
    for _ in range(MV):
        mv=str(rng.choice(['more','less','shift','through','swap'],p=[.2,.2,.2,.3,.1])); used=np.nonzero(x>1e-9)[0]; ch={}
        s10=[i for i in used if NAME[F[int(i)]]=='S10>T8']
        if WANT and s10 and rng.random()<.25: f=F[int(rng.choice(s10))]; mv='less'; ch={f:-1.}
        elif mv in('more','less'): f=F[int(rng.choice(used))]; ch={f:1. if mv=='more' else -1.}
        elif mv=='shift': f=F[int(rng.choice(used))]; g=arc[NAME[f]].get(int(rng.integers(TT))); ch={f:-1.,g:1.} if g is not None and g!=f else {}
        elif mv=='swap':
            f=F[int(rng.choice(used))]; w=[n for n in AR if (n.split('>')[0]==SRC_[f])!=(n.split('>')[1]==DST_[f])]; g=arc[str(rng.choice(w))].get(PER[f] if rng.random()<.5 else int(rng.integers(TT))); ch={f:-1.,g:1.} if g is not None and g!=f else {}
        else:      # through a tank: in at t1, out at t2 > t1 (or out first, refilled later)
            z=int(rng.choice(zs)); T='T%d'%z; i_=[n for n in AR if n.endswith('>'+T)]; o_=[n for n in AR if n.startswith(T+'>')]; od=[n for n in o_ if n in DLV]; ot=[n for n in o_ if n not in DLV]
            n1=str(rng.choice([n for n in i_ if n[0]=='S'] if rng.random()<.6 else i_)); n2=str(rng.choice(od if od and rng.random()<(.7 if tilt=='deliver' else .4) else ot if ot else o_)); t1,t2=int(rng.integers(TT)),int(rng.integers(2 if tilt=='sendfirst' and n2 in ot else TT)); f,g=arc[n1].get(t1),arc[n2].get(t2); ch={f:1.,g:1.} if f is not None and g is not None else {}
            if tilt=='chain' and n1[0]=='T' and ch:
                h=arc.get('S%d>'%int(rng.choice(SUP))+n1.split('>')[0],{}).get(int(rng.integers(max(1,t1))))
                if h is not None: ch[h]=1.
        if not ch: continue
        tried[mv]+=1; ok=all(v<0 or x[fi[f]]>1e-9 or modes(x,f) for f,v in ch.items()); d=np.zeros(len(INV)); s=1e9
        if not ok: continue
        for f,v in ch.items(): c=fi[f]; d[G_.indices[G_.indptr[c]:G_.indptr[c+1]]]+=v*G_.data[G_.indptr[c]:G_.indptr[c+1]]; s=min(s,(float(P.ub[f])-x[c]) if v>0 else x[c])
        s=min(s,step(I,d)); 
        if s<1e-3: continue
        s*=1. if rng.random()<.5 else float(rng.uniform(.05,1.))
        def at(s_): y=x.copy(); [y.__setitem__(fi[f],y[fi[f]]+v*s_) for f,v in ch.items()]; y[y<1e-9]=0.; return y,I+s_*d
        y,J=at(s)
        # new flows of the same move must not block each other
        if any(x[fi[f]]<=1e-9 and not modes(np.where(np.arange(len(y))==fi[f],0.,y),f) for f,v in ch.items() if v>0): continue
        if worst(y,J)>1e-11:      # as far as the qualities allow
            l_,h_=0.,s
            for _ in range(22):
                m_=(l_+h_)/2; y,J=at(m_)
                if worst(y,J)>1e-11: h_=m_
                else: l_=m_
            if l_<1e-3: continue
            y,J=at(l_)
        if (y[(y>0)]<1e-4).any(): continue
        x=y; I=inv(x); acc[mv]+=1
    if np.abs(x-x0).sum()<.3 or (I<lo-1e-9).any() or (I>hi+1e-9).any(): continue
    V={f:float(v) for f,v in zip(F,x)}; V.update(zip(INV,np.clip(I,lo,hi).tolist())); V.update({SW[f]:float(V[f]>0) for f in F}); xx,_=full(V)
    v=violation(P,xx); v=max(v) if isinstance(v,(tuple,list)) else float(v)
    if v>1e-9: tried['rejected by violation()']+=1; continue
    if WANT and cls_(V) not in WANT:
        if rng.random()<.2 and cls_(V)[0]=='z': S.append(V)
        continue
    out.append([V[j] for j in keep]); kind.append('walk-'+tilt)
    if rng.random()<.5: S.append(V)      # later walks go on from here
    if len(out)%(5 if WANT else 50)==0: print(len(out),'plans',dict(Counter(kind)),'moves done',dict(acc),'of',dict(tried),'%.0fs'%(time.time()-T0),flush=True); np.savez_compressed(a[4],plans=np.array(out),kind=np.array(kind))
np.savez_compressed(a[4],plans=np.array(out),kind=np.array(kind)); print('done',len(out),'plans','%.0fs'%(time.time()-T0))
