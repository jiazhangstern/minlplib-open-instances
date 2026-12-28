"""owncuts.py: independent check of every first-delivery cut that the 37 class models use (LP rounds; no code of fd.py for the cuts, their groups or their coefficients).
Records each cut that core.py puts into a class model.  For its (tank z, customer d, period t) an own linear program finds the SMALLEST value of the left side over all ways in which z can reach its first delivery in period <= t:
variables: every single flow (arc, period) before t with its composition by component; own rows: composition of the tank from its initial lot, limits of customer d for the contents, limits of other customers for earlier deliveries,
a source tank passes on, besides its own lot, only what it received before (totals, by component).  Amount cuts: least value >= beta.  Rounded cuts: checked from the amount cut they come from: coefficient >= alpha/s for every flow (sum over all groups), right side <= ceil(beta/s)."""
import os,sys; os.environ['LIGHT']='1'; os.environ['NM']='gabriel10'
import core,fd,classes as K, numpy as np, time, math, re, highspy
from collections import defaultdict
from core import *
T0=time.time(); rec=[]; m0=core.mkcut; r0=core.rcut; f0=core.fixcut
def mk(z,d,t,al,be,off=()): c=m0(z,d,t,al,be,off); rec.append(['a',z,d,t,tuple(al),be,None,c,set(off)]); return c
def rc(z,d,t,al,be,s,off=()): c=r0(z,d,t,al,be,s,off); rec.append(['r',z,d,t,tuple(al),be,s,c,set(off)]); return c
FX={}
def fx(c,m): o=f0(c,m); FX[id(c)]=(c,o,set(m.ix)); return o
core.mkcut,core.rcut,core.fixcut=mk,rc,fx
ms=Model.solve
if 'OLDCUT' in os.environ:      # control: the error of 28 December put back (last coefficient wins)
    def oc(z,d,t,al,off=()):
        c={}
        for a,fl in zip(al,GR[z,d,t]):
            if a>1e-9: c.update({f:float(a) for f in fl if f not in off})
        return c
    fd.coef=oc; m0=lambda z,d,t,al,be,off=():(-1e-7,{('u',z,d,t):-be,**oc(z,d,t,al,off)},1e30); fd.mkcut=m0
def solve(s,tl,seed=1,threads=1,log=None,gap=1e-5,lp=False,start=None,**o):
    if lp: return ms(s,tl,seed,threads,None,gap,True,None)
    s.h=ms and None; raise StopIteration
Model.solve=solve
# ---- own data: arcs from NAME/PER of the file, lots, limits
FL=[(f,NAME[f].split('>')[0],NAME[f].split('>')[1],PER[f]) for f in SW]
def own_groups(z,d,t):
    """my own meaning of each entry of alpha, in the order documented in fd.py: sources of z, sent to tanks, other customers, then receipts of the source tanks"""
    T='T%d'%z; src=[y for y in ['S%d'%i for i in SUP]+['T%d'%y for y in range(NT)] if y!=T and any(a==y and b==T for _,a,b,_ in FL)]; oth=[e for e in ('D1','D2') if e!=d and any(a==T and b==e for _,a,b,_ in FL)]
    G=[[f for f,a,b,p in FL if a==y and b==T and p<t] for y in src]; G.append([f for f,a,b,p in FL if a==T and b[0]=='T' and p<t]); G+=[[f for f,a,b,p in FL if a==T and b==e and p<t] for e in oth]
    for y in src:
        if y[0]=='S': continue
        for S_ in ['S%d'%i for i in SUP if any(a=='S%d'%i and b==y for _,a,b,_ in FL)]: G.append([f for f,a,b,p in FL if a==S_ and b==y and p<t-1])
        G.append([f for f,a,b,p in FL if a[0]=='T' and b==y and p<t-1])
    return src,oth,G
def lim(z,d): return sorted({tuple(round(a*q[i,k]-l,12) for i in range(ns)) for f,a_,b_,p in FL if a_=='T%d'%z and b_==d for _,k,a,l in LIM[SW[f]]})
LPc={}
def least(z,d,al):
    """least value of alpha.(groups) at a first delivery; amounts in total over time (free of period: weaker, so the least value is not too large)"""
    key=(z,d,al)
    if key in LPc: return LPc[key]
    src,oth,_=own_groups(z,d,TT); C=[]; ix={}; R=[]
    def v(n,c=0.): ix[n]=len(C); C.append(c); return n
    k=0
    for y in src:
        for i in range(ns): v(('g',y,i),al[k])
        if y[0]=='S': [R.append((0,{('g',y,i):1.},0)) for i in range(ns) if i!=int(y[1:])]
        k+=1
    for i in range(ns): v(('r',i),al[k])
    k+=1
    for e in oth:
        for i in range(ns): v(('e',e,i),al[k])
        k+=1; [R.append((-1e30,{('e',e,i):w[i] for i in range(ns)},0.)) for w in lim(z,e)]
    for y in src:
        if y[0]=='S': continue
        yy=int(y[1:]); sup=[i for i in SUP if any(a=='S%d'%i and b==y for _,a,b,_ in FL)]
        for i in sup: v(('s',y,i),al[k]); k+=1
        for i in range(ns): v(('t',y,i),al[k])
        k+=1; oi,ol=ini[yy]
        for i in range(ns): R.append((-1e30,{('g',y,i):1.,('t',y,i):-1.,**({('s',y,i):-1.} if i in sup else {})},ol if i==oi else 0.))
    assert k==len(al),(k,len(al))
    a0,lot=ini[z]
    for i in range(ns):
        v(('n',i)); r={('n',i):1.,('r',i):1.}; r.update({('e',e,i):1. for e in oth}); r.update({('g',y,i):-1. for y in src}); R.append((lot if i==a0 else 0.,r,lot if i==a0 else 0.))
    R.append((-1e30,{('n',i):1. for i in range(ns)},CAP[z])); [R.append((-1e30,{('n',i):w[i] for i in range(ns)},0.)) for w in lim(z,d)]
    m=Model(); [m.var(n,0.,1e30,-C[j]) for n,j in ix.items()]; m.rows=R; r=ms(m,60,lp=True); LPc[key]=(-r[1] if r[0]=='Optimal' else (1e30 if r[0]=='Infeasible' else -1e30)); return LPc[key]
def fold(c,keysin):      # own: smallest valid coefficients on the columns of the model
    pass
nbad=0; tot=Counter(); worst=1e9
OWN=lambda z,d,t,_c={}: _c.setdefault((z,d,t),own_groups(z,d,t)[2])
rows=lambda l: [] if l is None else [(float(l[0]),{('N','S10>T8'):1.},float(l[1]))]; mkm=lambda M:[{(z,d) for z in S for d in DD if (z,d) in VV} for S in M]; BFS={b:f for f,b in SW.items()}
for c in (sys.argv[1:] or K.names()):
    IN,TS,M,l,ph=K.setting(c); rec.clear(); FX.clear(); fd.seen.clear(); fd.KEEP.clear(); os.environ['PH']=''; st='LP infeasible or no optimum'
    try: r=runc('own',10,1,1,IN,TS,mkm(M),238.3797,rows(l),quiet=True)
    except StopIteration: st='all cuts built'
    n=0
    for kind,z,d,t,al,be,s,cut,off in rec:
        n+=1; tot[kind]+=1; G=OWN(z,d,t); assert len(G)==len(al),(len(G),len(al)); W=defaultdict(float)
        for a,g_ in zip(al,G):
            for f in g_: W[f]+=max(a,0.) if f not in off else 0.
        lv=least(z,d,tuple(max(a,0.) for a in al)); slack=lv-be; worst=min(worst,slack/max(1e-9,abs(be))); A,row,B=cut; u=-row['u',z,d,t]; bad=[]
        if slack<-1e-6*max(1,abs(be)): bad.append('least value %.9f < beta %.9f'%(lv,be))
        if kind=='a':
            if u>be+1e-9: bad.append('beta')
            bad+=['coefficient %s %g < %g'%(NAME[f],row.get(f,0.),w) for f,w in W.items() if w>row.get(f,0.)+2e-9]
        else:
            if u>math.ceil(be/s-1e-6)+1e-9: bad.append('rounded right side')
            bad+=['rounded coefficient %s %g < %g'%(NAME[f],row.get(SW[f],0.),w/s) for f,w in W.items() if w/s>row.get(SW[f],0.)+2e-8]; bad+=['not integer' for j,v in row.items() if abs(v-round(v))>0]
        if id(cut) in FX and FX[id(cut)][0] is cut:      # totals in place of single flows: coefficient of the total at least that of each flow
            o=FX[id(cut)][1]; keys=FX[id(cut)][2]; tot['folded']+=1
            if o[0]>A+1e-12 or o[2]!=B: bad.append('sides')
            for j,v in row.items():
                if j in keys: k_=j
                else: f=j if j in SW else BFS[j]; k_=('F' if j in SW else 'N',NAME[f])
                if k_ not in keys: bad.append('no column for %s'%str(k_)) if not (j in off or (BFS.get(j) in off)) else None
                elif (o[1].get(k_,0.)<v-1e-12 if v>0 else o[1].get(k_,0.)>v+1e-12 or o[1].get(k_)<v-1e-12): bad.append('folded coefficient')
        if bad:
            nbad+=1
            if nbad<15: print('BAD',c,kind,z,d,t,bad[:3],flush=True)
    print(c,st,'cuts',n,'bad so far',nbad,'%.0fs'%(time.time()-T0),flush=True)
print('RESULT cuts',dict(tot),'different (tank, customer, alpha)',len(LPc),'smallest (least value - beta)/beta %.2e'%worst,'bad',nbad,'%.0fs'%(time.time()-T0))
