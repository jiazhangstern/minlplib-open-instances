"""iph.py: exact phases of tank 8 as a disjunctive relaxation, added to the merged model.
 Tank z alternates between receiving and sending; phase k = (receive, send).  Contents after the receipts A[k,c], after the sendings R[k,c] = rho_k A[k,c] with the same rho_k for all components.
 rho_k lies in one of the intervals of GRID: l A <= R <= u A in that interval (disaggregated).  K phases; with LASTFREE=1 all later phases together are free (no claim), otherwise plans with more than K phases are excluded.
 env IPK (phases), IPG (number of intervals or list), PZ (tank)"""
import cell; from cell import *; import cell as _c
PZ=int(os.environ.get('PZ','8')); IPK=int(os.environ.get('IPK','4')); _g=os.environ.get('IPG','5'); IPG=[float(v) for v in _g.split(',')] if ',' in _g else [j/int(_g) for j in range(int(_g)+1)]
def addphase(m,z=PZ,K=IPK,GR=IPG,KN=(5,7,10,8,14,17)):
    T='T%d'%z; A=[n for n in ARC if ('F',n) in m.ix]; inn=[n for n in A if DST[n]==T]; out=[n for n in A if SRC[n]==T]; dn=[n for n in out if DST[n][0]=='D']; on=[n for n in out if DST[n][0]=='T']
    comps=defaultdict(set)
    for n in inn+out:
        if SRC[n][0]=='S': comps[n]={int(SRC[n][1:])}
        else: comps[n]={i for i in range(ns) if ('g',n,i) in m.sm.ix}
    allc=sorted({ini[z][0]}|{i for n in inn for i in comps[n]}); G=[(i,[i]) for i in KN if i in allc]; o_=[i for i in allc if i not in KN]; G+=[('o',o_)] if o_ else []; cs=[c for c,_ in G]; gm=dict(G); grp={i:c for c,me in G for i in me}; CP=float(CAP[z]); H=2*K; GP=[(p,p) for p in GR[1]] if isinstance(GR,tuple) else list(zip(GR[:-1],GR[1:])); J=range(len(GP))
    g_=lambda n,i:('F',n) if SRC[n][0]=='S' else m.nm['g',n,i]
    for t in range(TT):
        for h in range(H): m.var(('ph%d'%z,t,h),0.,1.,0.,1)
        m.row(1.,{('ph%d'%z,t,h):1. for h in range(H)},1.); si={SW[arc[n][t]]:1. for n in inn if t in arc[n]}; so={SW[arc[n][t]]:1. for n in out if t in arc[n]}
        for h in range(1,H):
            hi={('ph%d'%z,t,h_):1. for h_ in range(h,H)}; pr={('ph%d'%z,t-1,h_):-1. for h_ in range(h,H)} if t else {}
            if t: m.row(0.,{**hi,**pr},1.); m.row(-1e30,{**hi,**{('ph%d'%z,t-1,h_):-1. for h_ in range(h-1,H)}},0.)
            elif h>1: m.row(0.,hi,0.)
            # a new half begins only with activity
            m.row(-1e30,{**hi,**pr,**{b:-1. for b in (so if h%2 else si)}},0.)
        for b in si: m.row(-1e30,{b:1.,**{('ph%d'%z,t,h):-1. for h in range(0,H,2)}},0.)
        for b in so: m.row(-1e30,{b:1.,**{('ph%d'%z,t,h):-1. for h in range(1,H,2)}},0.)
    if 'MINPH' in os.environ: m.row(1.,{('ph%d'%z,TT-1,h):1. for h in range(2*int(os.environ['MINPH'])-2,H)},1e30)      # at least MINPH phases are used
    inp=defaultdict(dict); ouD=defaultdict(dict); ouO=defaultdict(dict)
    # flows by phase; connections of the same kind may be taken together (KEEPARC: tanks that stay single)
    single={'T13','T15'} if 'LIGHT' in os.environ else {'T%d'%y for y in range(NT)}
    zero=lambda n:m.ub[m.ix['F',n]]<=0.
    GA=defaultdict(list)
    for n in inn+out:
        if zero(n): continue
        o_=SRC[n] if n in inn else DST[n]; GA[('in' if n in inn else 'out'),(o_ if o_[0]!='T' or o_ in single else 'rest')].append(n)
    for (io,o_),ns_ in GA.items():
        par=0 if io=='in' else 1; tot=defaultdict(dict); key=io+o_; cap_=min(2,len(ns_)); co=sorted({grp[i] for n in ns_ for i in comps[n]},key=str)
        for t in range(TT):
            fl=[arc[n][t] for n in ns_ if t in arc[n]]
            if not fl: continue
            d={f:-1. for f in fl}
            for k in range(K): m.var(('pf%d'%z,key,t,k),0.,float(cap_)); m.row(-1e30,{('pf%d'%z,key,t,k):1.,('ph%d'%z,t,2*k+par):-float(cap_)},0.); d['pf%d'%z,key,t,k]=1.; tot[k]['pf%d'%z,key,t,k]=1.
            m.row(0.,d,0.)
        for k in range(K):
            d=dict(tot[k])
            for c in co: m.var(('pg%d'%z,key,k,c),0.,20.); d['pg%d'%z,key,k,c]=-1.; (inp if io=='in' else ouD if o_[0]=='D' else ouO)[k,c]['pg%d'%z,key,k,c]=1.
            m.row(0.,d,0.)
        for c in co: m.row(0.,{**{('pg%d'%z,key,k,c):1. for k in range(K)},**{g_(n,i):-1. for n in ns_ for i in comps[n] if grp[i]==c}},0.)
        # first period: composition of the initial lot
    a0,lot=ini[z]
    for k in range(K):
        for c in cs: m.var(('pA%d'%z,k,c),0.,CP); m.var(('pR%d'%z,k,c),0.,CP)
        m.row(-1e30,{('pA%d'%z,k,c):1. for c in cs},CP)
        for j in J:
            m.var(('pw%d'%z,k,j),0.,1.,0.,1)
            for c in cs: m.var(('pa%d'%z,k,c,j),0.,CP); m.var(('pr%d'%z,k,c,j),0.,CP); m.row(-1e30,{('pr%d'%z,k,c,j):1.,('pa%d'%z,k,c,j):-GP[j][1]},0.); m.row(0.,{('pr%d'%z,k,c,j):1.,('pa%d'%z,k,c,j):-GP[j][0]},1e30)
            m.row(-1e30,{**{('pa%d'%z,k,c,j):1. for c in cs},('pw%d'%z,k,j):-CP},0.)
        m.row(1.,{('pw%d'%z,k,j):1. for j in J},1.)
        for c in cs:
            m.row(0.,{**{('pa%d'%z,k,c,j):1. for j in J},('pA%d'%z,k,c):-1.},0.); m.row(0.,{**{('pr%d'%z,k,c,j):1. for j in J},('pR%d'%z,k,c):-1.},0.); b=lot if (c==grp[a0] and k==0) else 0.
            m.row(-b,{**inp[k,c],**({('pR%d'%z,k-1,c):1.} if k else {}),('pA%d'%z,k,c):-1.},-b); m.row(0.,{**ouD[k,c],**ouO[k,c],('pR%d'%z,k,c):1.,('pA%d'%z,k,c):-1.},0.)
        # nothing sent -> the last interval (rho=1)
        for n in dn:
            e=DST[n]; m.var(('pb%d'%z,k,e),0.,1.,0.,1)
            if zero(n): continue
            for t in arc[n]: m.row(-1e30,{('pf%d'%z,'out'+e,t,k):1.,('pb%d'%z,k,e):-1.},0.)
            for v in VV[z,e]:
                vv={c:min(v[i] for i in gm[c]) for c in cs}; M_=CP*max(vv.values())
                if M_>1e-12: m.row(-1e30,{**{('pA%d'%z,k,c):w for c,w in vv.items() if abs(w)>1e-12},('pb%d'%z,k,e):M_},M_+1e-6)
                m.row(-1e30,{('pg%d'%z,'out'+e,k,c):vv[c] for c in cs if ('pg%d'%z,'out'+e,k,c) in m.ix and abs(vv[c])>1e-12},1e-6)
                # out of the same phase to other tanks and the rest: also inside the limits if the phase delivers (same composition)
                w=CP*max(max(vv.values()),0.)
                if w>1e-12:
                    d={x_:vv[c]*q_ for c in cs for x_,q_ in ouO[k,c].items() if abs(vv[c])>1e-12}
                    if d: m.row(-1e30,{**d,('pb%d'%z,k,e):w},w+1e-6)
                    m.row(-1e30,{**{('pR%d'%z,k,c):vv[c] for c in cs if abs(vv[c])>1e-12},('pb%d'%z,k,e):w},w+1e-6)
    return m
_orig=_c.merged
COPT={}
def patched(*a,**k): return addphase(_orig(*a,**k),KN=tuple(KN) if KN else tuple(range(ns)))
_c.EXTRA=lambda m: addphase(m,KN=tuple(KN) if KN else tuple(range(ns)))
def pt(f): x=np.load(f); return {j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)}
if __name__=='__main__' and sys.argv[1]=='check':
    IN={int(v) for v in sys.argv[2].split(',')}; CE=[int(v) for v in sys.argv[3].split(',') if v!='-']
    for f in sys.argv[4:]:
        V=pt(f)
        if not {dl[f_] for f_ in dl if V[f_]>1e-7}<=IN: print(f,'other tanks deliver'); continue
        m=patched(IN,CE,KN=KN); dl_=1e-6
        for f_ in SW:
            i=m.ix[f_]; v=V[f_]; o_n=float(v>1e-7); m.lb[i]=max(0.,v-dl_)*o_n; m.ub[i]=(v+dl_)*o_n; i=m.ix[SW[f_]]; m.lb[i]=m.ub[i]=o_n
        t0=time.time(); r=m.solve(300,presolve='on'); print(os.path.basename(f),total(V),r[:3],'columns',len(m.ub),'rows',len(m.rows),'%.1fs'%(time.time()-t0),flush=True)
        if r[3] is not None: print('   phases',''.join(str(h) for t in range(TT) for h in range(2*IPK) if r[3][m.ix['ph%d'%PZ,t,h]]>.5))
elif __name__=='__main__':
    a=sys.argv; sset=lambda s:set(range(NT)) if s=='all' else {int(v) for v in s.split(',') if v!='-'}; must=[{(int(z),d) for d in DD if (int(z),d) in VV} for z in a[7].split(',')] if a[7]!='-' else []; must+=[{(int(z),d) for d in DD if (int(z),d) in VV} for z in os.environ.get('MUST2','').split(',') if z]
    r=run(a[1],float(a[2]),int(a[3]),int(a[4]),sset(a[5]),sset(a[6]),must,None if a[8]=='-' else float(a[8]),[parse(s) for s in a[9:]]); print('IPH K',IPK,'grid',_g,' '.join(a[1:]),'->',r[0],'value',r[1],'bound %.6f'%r[2],'nodes',r[3],r[4],'%.0fs'%r[5],flush=True)
    if r[6] is not None: F=r[7].flows(r[6]); np.save(OUT+'iph_%s.npy'%a[1],np.array([F[j] for j in keep])); print(plan(r[7],r[6])); print('   phases',''.join(str(h) for t in range(TT) for h in range(2*IPK) if r[6][r[7].ix['ph%d'%PZ,t,h]]>.5)); print(keepbest(F,a[1])); print([b for b in simulate(F)[1] if b[3]>1e-6])
