"""tph.py: contents of tank z in every period with the same send ratio for all components (relaxed to an interval per period).  No limit on the number of alternations.
 C[t,c]: contents at the start of period t; a period either receives or sends.  What stays R = rho*C, rho in one of the intervals GR (binaries), out = C - R; C[t+1] = R + in."""
from iph import *
def addtime(m,z,GR,KN=(5,7,10,8,14,17),single=('T13','T15')):
    T='T%d'%z; A=[n for n in ARC if ('F',n) in m.ix and m.ub[m.ix['F',n]]>0.]; inn=[n for n in A if DST[n]==T]; out=[n for n in A if SRC[n]==T]; comps={}
    for n in inn+out: comps[n]={int(SRC[n][1:])} if SRC[n][0]=='S' else {i for i in range(ns) if ('g',n,i) in m.sm.ix}
    allc=sorted({ini[z][0]}|{i for n in inn for i in comps[n]}); G=[(i,[i]) for i in KN if i in allc]; o_=[i for i in allc if i not in KN]; G+=[('o',o_)] if o_ else []; cs=[c for c,_ in G]; gm=dict(G); grp={i:c for c,me in G for i in me}; CP=float(CAP[z]); GP=list(zip(GR[:-1],GR[1:])); J=range(len(GP)); N=lambda *k:('t%d'%z,)+k
    g_=lambda n,i:('F',n) if SRC[n][0]=='S' else m.nm['g',n,i]
    a0,lot=ini[z]
    for t in range(TT+1):
        for c in cs: m.var(N('C',t,c),0.,CP) if t else m.var(N('C',t,c),lot*float(c==grp[a0]),lot*float(c==grp[a0]))
        m.row(-1e30,{N('C',t,c):1. for c in cs},CP)
    GA=defaultdict(list)
    for n in inn+out: o=SRC[n] if n in inn else DST[n]; GA['in' if n in inn else 'out',(o if o[0]!='T' or o in single else 'rest')].append(n)
    inp=defaultdict(dict); ouD=defaultdict(dict); ouO=defaultdict(dict)
    for (io,o),ns_ in GA.items():
        co=sorted({grp[i] for n in ns_ for i in comps[n]},key=str); tot=defaultdict(dict)
        for t in range(TT):
            fl=[arc[n][t] for n in ns_ if t in arc[n]]
            if not fl: continue
            d={f:-1. for f in fl}
            for c in co: v=N('x',io+o,t,c); m.var(v,0.,CP); d[v]=1.; tot[c][v]=1.; (inp if io=='in' else ouD if o[0]=='D' else ouO)[t,c][v]=1.
            m.row(0.,d,0.)
        for c in co: m.row(0.,{**tot[c],**{g_(n,i):-1. for n in ns_ for i in comps[n] if grp[i]==c}},0.)
    for t in range(TT):
        so=[SW[arc[n][t]] for n in out if t in arc[n]]
        for j in J:
            m.var(N('w',t,j),0.,1.,0.,1)
            for c in cs: m.var(N('a',t,c,j),0.,CP); m.var(N('r',t,c,j),0.,CP); m.row(-1e30,{N('r',t,c,j):1.,N('a',t,c,j):-GP[j][1]},0.); m.row(0.,{N('r',t,c,j):1.,N('a',t,c,j):-GP[j][0]},1e30)
            m.row(-1e30,{**{N('a',t,c,j):1. for c in cs},N('w',t,j):-CP},0.)
        m.row(1.,{N('w',t,j):1. for j in J},1.); m.row(1.,{N('w',t,len(GP)-1):1.,**{b:1. for b in so}},1e30)      # nothing sent: ratio 1
        for c in cs:
            m.row(0.,{**{N('a',t,c,j):1. for j in J},N('C',t,c):-1.},0.)
            m.row(0.,{**{N('r',t,c,j):1. for j in J},**ouD[t,c],**ouO[t,c],N('C',t,c):-1.},0.)
            m.row(0.,{**{N('r',t,c,j):1. for j in J},**inp[t,c],N('C',t+1,c):-1.},0.)
        for n in out:
            if DST[n][0]!='D' or t not in arc[n]: continue
            b=SW[arc[n][t]]; f=arc[n][t]
            for v in VV[z,DST[n]]:
                vv={c:min(v[i] for i in gm[c]) for c in cs}; M_=CP*max(vv.values())
                m.row(-1e30,{N('x','out'+DST[n],t,c):vv[c] for c in cs if abs(vv[c])>1e-12 and N('x','out'+DST[n],t,c) in m.ix},1e-6)
                if M_>1e-12: m.row(-1e30,{**{N('C',t,c):w for c,w in vv.items() if abs(w)>1e-12},b:M_},M_+1e-6); m.row(-1e30,{**{N('r',t,c,j):vv[c] for c in cs for j in J if abs(vv[c])>1e-12},b:M_},M_+1e-6)
    return m
