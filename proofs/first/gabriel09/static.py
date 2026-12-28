"""static.py: time-aggregated relaxation.  Per arc: F = total flow, N = number of lots (integer), F <= N; per tank contents balance by component; per (tank,customer) the state at the first delivery.
 Every feasible plan of the original model (unused switches off) gives a point of this model with the same value."""
from fd import *
Fc={};Nc={}
for f,b in SW.items():
    n=NAME[f]; a=float(P.g.get(f,0.)); c=float(P.g.get(b,0.)); assert abs(Fc.setdefault(n,a)-a)<1e-12 and abs(Nc.setdefault(n,c)-c)<1e-12,'costs change with time'
assert all(abs(v)<1e-15 or j in SW or j in set(SW.values()) for j,v in P.g.items()),'other objective terms'
ARC=sorted(arc); SRC={n:n.split('>')[0] for n in ARC}; DST={n:n.split('>')[1] for n in ARC}
BR=[0.,.5,1.,1.5,2.,2.5,3.,4.,5.,7.,10.,40.]
def build(IN=None,must=(),target=None,first=True,integer=True,last=True,mix=True):
    """IN: tanks that may deliver; must: list of sets of (z,d): at least one of each set delivers"""
    m=Model(); cs=range(ns); okd=lambda n:not(DST[n][0]=='D' and SRC[n][0]=='T') or (IN is None or int(SRC[n][1:]) in IN); A=[n for n in ARC if okd(n)]; A=[n for n in A]
    for n in A: m.var(('F',n),0.,float(len(arc[n])),Fc[n]); m.var(('N',n),0.,float(len(arc[n])),Nc[n],int(integer)); m.row(-1e30,{('F',n):1.,('N',n):-1.},0.)
    if target is not None: m.row(target,{**{('F',n):Fc[n] for n in A if Fc[n]},**{('N',n):Nc[n] for n in A if Nc[n]}},1e30)
    for ci_,ch in enumerate(chains):
        S=KIND[ci_]=='S'; nm=CN[ci_]; a=[n for n in A if (SRC[n] if S else DST[n])==nm]; tot=0.; d={('F',n):1. for n in a}
        for t,(I,r,c) in enumerate(ch): tot+=c
        # inventory at the end: tot -+ flow in [0,ub]
        ub=float(P.ub[ch[-1][0]]); lb=float(P.lb[ch[-1][0]])
        if S: m.row(tot-ub,d,tot-lb); need=tot-ub
        else: m.row(lb-tot,d,ub-tot); need=lb-tot
        if need>1e-9: m.row(math.ceil(need-1e-9),{('N',n):1. for n in a},1e30)
    comps={}
    for n in A:
        s=SRC[n]
        if s[0]=='S': comps[n]=[int(s[1:])]
        else: comps[n]=sorted(can[int(s[1:]),TT-1])
        if s[0]=='T':
            for i in comps[n]: m.var(('g',n,i),0.,float(len(arc[n])))
            d={('g',n,i):1. for i in comps[n]}; d['F',n]=-1.; m.row(0.,d,0.)
    G_=lambda n,i:('F',n) if SRC[n][0]=='S' else ('g',n,i)
    for z in range(NT):
        T='T%d'%z; a0,lot=ini[z]; inn=[n for n in A if DST[n]==T]; out=[n for n in A if SRC[n]==T]; cz=sorted(can[z,TT])
        for i in cz: m.var(('I',z,i),0.,CAP[z])
        m.row(0.,{('I',z,i):1. for i in cz},CAP[z])
        for i in cz:
            d={('I',z,i):1.}
            for n in inn:
                if i in comps[n]: d[G_(n,i)]=-1.
            for n in out:
                if i in comps[n]: d[G_(n,i)]=1.
            m.row(lot if i==a0 else 0.,d,lot if i==a0 else 0.)
        # mixing: sending f from an inventory I <= CAP leaves the part 1-f/I <= exp(-f/CAP) of the initial lot, so sent own lot >= lot*(1-exp(-Q/CAP)), Q = all that is sent (concave: secants on segments)
        if mix and any(DST[n][0]=='D' for n in out):
            J=range(len(BR)); ph=[lot*(1-math.exp(-q_/CAP[z])) for q_ in BR]
            for j in J: m.var(('la',z,j),0.,1.)
            for j in J[:-1]: m.var(('se',z,j),0.,1.,0.,int(integer))
            m.row(1.,{('la',z,j):1. for j in J},1.); m.row(1.,{('se',z,j):1. for j in J[:-1]},1.)
            for j in J: m.row(-1e30,{('la',z,j):1.,**{('se',z,k):-1. for k in (j-1,j) if 0<=k<len(BR)-1}},0.)
            m.row(0.,{**{('F',n):1. for n in out},**{('la',z,j):-BR[j] for j in J}},0.); m.row(-1e-9,{**{('g',n,a0):1. for n in out},**{('la',z,j):-ph[j]*(1-1e-12) for j in J}},1e30)
        for n in out:
            if DST[n][0]=='D': m.var(('u',z,DST[n]),0.,1.,0.,int(integer))
            if DST[n][0]=='D' and last:      # after the last delivery: contents rem (limits hold), later inflow af <= inflow, later outflow lf <= other outflow; final contents = rem + af - lf
                e_=DST[n]; k=('L',z,e_); oo=[o for o in out if o!=n]
                for i in cz: m.var(('rem',k,i),0.,CAP[z])
                m.row(-1e30,{**{('rem',k,i):1. for i in cz},('u',z,e_):-CAP[z]},0.) if ('u',z,e_) in m.ix else None
                for v in VV[z,e_]: m.row(-1e30,{('rem',k,i):v[i] for i in cz if abs(v[i])>1e-12},0.)
                for i in cz:
                    m.var(('af',k,i),0.,99.); m.row(-1e30,{('af',k,i):1.,**{G_(o,i):-1. for o in inn if i in comps[o]}},0.); m.var(('lf',k,i),0.,99.); m.row(-1e30,{('lf',k,i):1.,**{G_(o,i):-1. for o in oo if i in comps[o]}},0.)
                    # final - rem - af + lf = 0 if the tank delivers; free otherwise
                    d={('I',z,i):1.,('rem',k,i):-1.,('af',k,i):-1.,('lf',k,i):1.}; m.row(-1e30,{**d,('u',z,e_):CAP[z]},CAP[z]); m.row(-99.,{**d,('u',z,e_):-99.},1e30)
            if DST[n][0]=='D':
                for v in VV[z,DST[n]]: m.row(-1e30,{('g',n,i):v[i] for i in comps[n] if abs(v[i])>1e-12},0.)
                m.row(-1e30,{('N',n):1.,('u',z,DST[n]):-float(len(arc[n]))},0.); m.row(-1e30,{('N',n):-1.,('u',z,DST[n]):1.},0.)
                if not first: continue
                e_=DST[n]; k=(z,e_); d2=[o for o in out if DST[o][0]=='D' and o!=n]; tr=[o for o in out if DST[o][0]=='T']
                for i in cz: m.var(('n',k,i),0.,CAP[z])
                m.row(0.,{**{('n',k,i):1. for i in cz},('u',z,e_):-CAP[z]},0.) if False else m.row(-1e30,{**{('n',k,i):1. for i in cz},('u',z,e_):-CAP[z]},0.)
                for v in VV[k]: m.row(-1e30,{('n',k,i):v[i] for i in cz if abs(v[i])>1e-12},0.)
                for o in d2+inn:
                    for i in comps[o]: m.var(('h',k,o,i),0.,99.); m.row(-1e30,{('h',k,o,i):1.,G_(o,i):-1.},0.)
                for i in comps[n]: m.var(('h',k,'R',i),0.,99.); m.row(-1e30,{('h',k,'R',i):1.,**{G_(o,i):-1. for o in tr}},0.)
                for i in cz:
                    d={('n',k,i):1.}
                    if i==a0: d['u',z,e_]=-lot
                    for o in inn:
                        if i in comps[o]: d['h',k,o,i]=-1.
                    if i in comps[n]: d['h',k,'R',i]=1.
                    for o in d2:
                        if i in comps[o]: d['h',k,o,i]=1.
                    m.row(0.,d,0.)
                for o in d2:
                    for v in VV[z,DST[o]]: m.row(-1e30,{('h',k,o,i):v[i] for i in comps[o] if abs(v[i])>1e-12},0.)
    for s in must: m.row(1.,{('u',z,d):1. for z,d in s},1e30)
    return m
def plan(m,x):
    o=[]
    for n in ARC:
        if ('F',n) in m.ix and x[m.ix['F',n]]>1e-6: o.append('%s %.3f/%d'%(n,x[m.ix['F',n]],round(x[m.ix['N',n]])))
    return ' | '.join(o)
def check(fn):
    x=np.load(fn); V={j:float(x[j]) for j in keep}; m=build(integer=False)
    for n in ARC: f=sum(V[a] for a in arc[n].values()); c=sum(V[a]>1e-9 for a in arc[n].values()); i=m.ix['F',n]; m.lb[i]=max(0,f-1e-8); m.ub[i]=f+1e-8; i=m.ix['N',n]; m.lb[i]=m.ub[i]=float(c)
    for z,d in VV: i=m.ix['u',z,d]; m.lb[i]=m.ub[i]=float(any(V[a]>1e-9 for a in arc['T%d>%s'%(z,d)].values()))
    r=m.solve(100,lp=True,presolve='off'); return total(V),r[:2]
if __name__=='__main__':
    import glob
    pts=[OUT+'best_%s.npy'%NM]+(sorted(glob.glob('../gab/x_*.npy')+glob.glob('../gab/e_*.npy')) if NM=='gabriel10' else [])
    for fn in pts: print(os.path.basename(fn),check(fn))
    t0=time.time(); m=build(); print('columns',len(m.ub),'rows',len(m.rows)); r=m.solve(100,lp=True); print('LP',r[:2],'%.1fs'%(time.time()-t0),flush=True)
    r=m.solve(float(sys.argv[1]),1,1,log=OUT+'static_%s.log'%NM); print('MIP',r[:3],'%.0fs'%(time.time()-t0)); print(plan(m,r[3]))
