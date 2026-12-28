"""phase.py TAG SECONDS SEED K GRID TARGET [PLAN.npy...]: search for good plans with deliveries from tanks 8 and 13 to D1 whose contents are exact.
 Tank 8 works in phases (receive, then send); the part that stays after the sending of a phase is a number of the grid {0,1/GRID,...,1}: then its contents are linear.  Tank 13: first it sends its own lot (14) only, then receives supply 7 only, then delivers.
 Tank 15 only sends its own lot (8).  Every solution is feasible for the original model.  With plans: only the connections they use (+ env MORE random ones)"""
from cell import *; import repair as RP
def pt(f): x=np.load(f); return {j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)}
def build_phase(K,GR,target,arcs=None,must8=True,z=8,inn=('S5','S7','S10','T13','T15')):
    rows=[]; m=merged({z,13},set(),[{(z,'D1')}] if must8 else [],target,rows); T='T%d'%z
    if arcs is not None:
        for n in ARC:
            if ('N',n) in m.ix and n not in arcs: m.ub[m.ix['N',n]]=0.
    zero=lambda n:m.ub.__setitem__(m.ix['N',n],0.) if ('N',n) in m.ix else None
    for n in ARC:
        if DST[n]==T and SRC[n] not in inn: zero(n)
        if DST[n]=='T13' and n!='S7>T13': zero(n)
        if DST[n]=='T15' and T+'>T15'!=n and 'T15' in inn: zero(n)
        if n==T+'>T15' and 'T15' in inn: zero(n)
        if DST[n]=='D2' and SRC[n] in(T,'T13'): zero(n)
    act=lambda n:('N',n) in m.ix and m.ub[m.ix['N',n]]>0
    # stages of tank 13
    for t in range(TT):
        for s in range(3): m.var(('s13',t,s),0.,1.,0.,1)
        m.row(1.,{('s13',t,s):1. for s in range(3)},1.)
        if t:
            for s in(1,2): m.row(0.,{**{('s13',t,s_):1. for s_ in range(s,3)},**{('s13',t-1,s_):-1. for s_ in range(s,3)}},1.)
    A13=[n for n in ARC if SRC[n]=='T13' and act(n)]; d={}
    for t in range(TT):
        for n in A13:
            f=arc[n].get(t)
            if f is None: continue
            m.row(-1e30,{SW[f]:1.,('s13',t,1):1.},1.)
            if DST[n][0]=='D': m.row(-1e30,{SW[f]:1.,('s13',t,2):-1.},0.)
        f=arc['S7>T13'].get(t)
        if f is not None: m.row(-1e30,{SW[f]:1.,('s13',t,0):1.},1.); m.var(('r13',t),0.,1.); m.row(-1e30,{('r13',t):1.,f:-1.},0.); m.row(-1e30,{('r13',t):1.,('s13',t,1):-1.},0.); d['r13',t]=1.
        for n in A13:
            f=arc[n].get(t)
            if f is None or DST[n][0]=='D': continue
            m.var(('o13',f),0.,1.); m.row(-1e30,{('o13',f):1.,f:-1.},0.); m.row(-1e30,{('o13',f):1.,('s13',t,0):-1.},0.); d['o13',f]=1.
    m.row(ini[13][1],d,1e30)
    # phases of tank z: halves h=0..2K-1 (even: receive, odd: send)
    H=2*K; cs=sorted({ini[z][0],8,14}|set(SUP)); cs=[c for c in cs]+['u']
    for t in range(TT):
        for h in range(H): m.var(('h',t,h),0.,1.,0.,1)
        m.row(1.,{('h',t,h):1. for h in range(H)},1.)
        if t:
            for h in range(1,H): m.row(0.,{**{('h',t,h_):1. for h_ in range(h,H)},**{('h',t-1,h_):-1. for h_ in range(h,H)}},1.)
    IN_=[n for n in ARC if DST[n]==T and act(n)]; OUT_=[n for n in ARC if SRC[n]==T and act(n)]
    for k in range(K):
        for c in cs: m.var(('A',k,c),0.,2.); m.var(('R',k,c),0.,2.)
        for r in range(GR+1):
            m.var(('w',k,r),0.,1.,0.,1)
            for c in cs: m.var(('Ar',k,c,r),0.,2.)
            m.row(-1e30,{**{('Ar',k,c,r):1. for c in cs},('w',k,r):-2.},0.)
        m.row(1.,{('w',k,r):1. for r in range(GR+1)},1.)
        for c in cs: m.row(0.,{**{('Ar',k,c,r):1. for r in range(GR+1)},('A',k,c):-1.},0.); m.row(0.,{**{('Ar',k,c,r):r/GR for r in range(GR+1)},('R',k,c):-1.},0.)
        m.row(-1e30,{('A',k,c):1. for c in cs},2.); m.var(('bD',k),0.,1.,0.,1)
        for v in VV[z,'D1']:
            vv={c:(v[c] if c!='u' else max(v[7],v[14])) for c in cs}; M_=2*max(vv.values())
            if M_>1e-12: m.row(-1e30,{**{('A',k,c):w for c,w in vv.items() if abs(w)>1e-12},('bD',k):M_},M_)
    inflow=defaultdict(dict); outflow=defaultdict(dict)
    for t in range(TT):
        for n in IN_:
            f=arc[n].get(t)
            if f is None: continue
            m.row(-1e30,{SW[f]:1.,**{('h',t,2*k):-1. for k in range(K)}},0.); d={f:-1.}
            for k in range(K):
                kinds=[int(SRC[n][1:])] if SRC[n][0]=='S' else ([ini[int(SRC[n][1:])][0]] if n!='T13>'+T else [14,'u'])
                for c in kinds:
                    m.var(('i',f,k,c),0.,1.); m.row(-1e30,{('i',f,k,c):1.,('h',t,2*k):-1.},0.); d['i',f,k,c]=1.; inflow[k,c]['i',f,k,c]=1.
                    if n=='T13>'+T: m.row(-1e30,{('i',f,k,c):1.,('s13',t,0 if c==14 else 2):-1.},0.)
            m.row(0.,d,0.)
        for n in OUT_:
            f=arc[n].get(t)
            if f is None: continue
            m.row(-1e30,{SW[f]:1.,**{('h',t,2*k+1):-1. for k in range(K)}},0.); d={f:-1.}
            for k in range(K):
                m.var(('o',f,k),0.,1.); m.row(-1e30,{('o',f,k):1.,('h',t,2*k+1):-1.},0.); d['o',f,k]=1.; outflow[k]['o',f,k]=1.
                if DST[n][0]=='D': m.row(-1e30,{SW[f]:1.,('h',t,2*k+1):1.,('bD',k):-1.},1.)
            m.row(0.,d,0.)
    a0,lot=ini[z]
    for k in range(K):
        for c in cs: m.row(-lot*float(c==a0 and k==0),{**{q_:v for q_,v in inflow[k,c].items()},('A',k,c):-1.,**({('R',k-1,c):1.} if k else {})},-lot*float(c==a0 and k==0))
        m.row(0.,{**outflow[k],**{('A',k,c):-1. for c in cs},**{('R',k,c):1. for c in cs}},0.)
    return m
if __name__=='__main__':
    a=sys.argv; tag,tl,seed,K,GR,TG=a[1],float(a[2]),int(a[3]),int(a[4]),int(a[5]),float(a[6]); rng=np.random.default_rng(seed); ar=None
    if len(a)>7:
        ar=set()
        for f in a[7:]: V=pt(f); ar|={NAME[f_] for f_ in SW if V[f_]>1e-6}
        R=[n for n in ARC if n not in ar and not(DST[n][0]=='D')]; ar|=set(rng.choice(R,min(len(R),int(os.environ.get('MORE','0'))),replace=False)); ar|={'T15>T8','T13>T8','S5>T8','S10>T8','T13>D1','T8>D1','S7>T13'}
    m=build_phase(K,GR,TG,ar); print(tag,'columns',len(m.ub),'rows',len(m.rows),'connections',len(ar) if ar else 'all',flush=True); t0=time.time()
    r=m.solve(tl,seed,1,log=OUT+'phase_%s.log'%tag); print(tag,r[:3],'%.0fs'%(time.time()-t0),flush=True)
    if r[3] is not None:
        F=m.flows(r[3]); np.save(OUT+'phase_%s.npy'%tag,np.array([F[j] for j in keep])); print('exact:',[(b[0],b[1],b[2],float(b[3])) for b in simulate(F)[1] if b[3]>1e-6],keepbest(F,tag),flush=True); show(F)
        q_=RP.repair([F],0,120,1,warm=[F]); print('polished',q_[:3],flush=True)
        if q_[3] is not None: print(keepbest(dict(q_[3]),tag+'p'),flush=True)
