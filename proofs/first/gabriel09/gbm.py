"""gbm.py: tools for the multi-period blending models gabriel09 / gabriel10 (instance: environment NM, default gabriel09)
 flow model  : all rows without qualities; pairs 'tank receives / tank sends' through one mode binary per tank and period; integer counters for sums of switches (lots)
 components  : contents of a tank as amounts of the supplies and initial lots; products share*flow by envelopes, optional segments of the inventory (binaries) that tighten them"""
import sys,os,math,time,pickle; W_=os.environ.get('WORKDIR',os.path.dirname(os.path.abspath(__file__))); os.chdir(W_); sys.path[:0]=['work','.']
from gabm import *; import numpy as np, highspy; from collections import Counter,defaultdict
NM=os.environ.get('NM','gabriel09'); OUT=os.environ.get('OUTDIR',''); g=G(NM); P=g.P; q=np.array(g.comp); ns=len(q); Cs=set(g.cloc); keep=[j for j in range(P.n) if j not in Cs]; nd={r[0]:r for r in g.nodes}; Iv={r[3]:r[0] for r in g.nodes}
prev={}
for r in g.nodes: f=[f for f in r[1] if f in Iv and f!=r[3]]; prev[r[0]]=Iv[f[0]] if f else None
def root(z):
    k=0
    while prev[z] is not None: z=prev[z]; k+=1
    return z,k
Z=sorted({root(z)[0] for z in nd}); ti={z:i for i,z in enumerate(Z)}; NT=len(Z); TP={z:(ti[root(z)[0]],root(z)[1]) for z in nd}; own=defaultdict(list)     # flow -> (tank, period, sign)
for r in g.nodes:
    for f in r[1]:
        if f not in Iv: own[f].append((*TP[r[0]],r[1][f]))
SW={}; pack=set(); base=[]
for k in g.rest:
    r={j:v for j,v in P.J[k].items() if v}
    if len(r)==2 and P.cu[k]==1 and all(j in g.B and v==1 for j,v in r.items()): pack.add(tuple(sorted(r))); continue
    b=[j for j in r if j in g.B]; f=[j for j in r if j not in g.B]; assert len(b)==1 and len(f)==1 and P.cu[k]==0 and r[f[0]]>0 and r[b[0]]<0,r; SW[f[0]]=b[0]; base.append((-1e30,r,0.))
for k,r,c in g.linall: base.append((c,{j:v for j,v in r.items() if v},c))
cov=set()
for z,L,c0,It,up,init,C in g.nodes:
    i_=[SW[f] for f in L if L[f]<0 and f not in Iv]; o_=[SW[f] for f in L if L[f]>0 and f!=It]; pr={tuple(sorted((a,b))) for a in i_ for b in o_}; assert pr<=pack; cov|=pr
    for b in i_: base.append((-1e30,{b:1.,('y',z):-1.},0.))
    for b in o_: base.append((-1e30,{b:1.,('y',z):1.},1.))
assert cov==pack
# chains of the supplies and demands
ini={ti[r[0]]:(g.ci[r[5]],r[2]) for r in g.nodes if r[2]}; SUP=[i for i in range(ns) if i not in {a for a,_ in ini.values()}]
TI={j for _,r,_ in g.lin for j in r if j not in SW}; nx={}; chains=[]
for _,r,c in g.lin:
    a=[j for j in r if j in TI and r[j]<0]; b=[j for j in r if j in TI and r[j]>0]; assert len(b)==1 and r[b[0]]==1
    if a: nx[a[0]]=(b[0],r,c)
for _,r,c in g.lin:
    if not any(j in TI and r[j]<0 for j in r):
        ch=[([j for j in r if j in TI][0],r,c)]
        while ch[-1][0] in nx: ch.append(nx[ch[-1][0]])
        chains.append(ch)
KIND=['S' if any(v>0 for _,r,_ in ch for j,v in r.items() if j not in TI) else 'D' for ch in chains]; NAME={}; PER={}; nD=0; CN=[]
for ci_,ch in enumerate(chains):
    if KIND[ci_]=='D': nD+=1; CN.append('D%d'%nD); continue
    cc=Counter(nd_[4][f][1] for _,r,_ in ch for f in r if f in own for nd_ in [n for n in g.nodes if f in n[1]][:1]); assert len(cc)==1; CN.append('S%d'%g.ci[list(cc)[0]])
fr={}; to={}
for f,o in own.items():
    for z,t,s in o: (fr if s>0 else to)[f]='T%d'%z; PER[f]=t
for ci_,ch in enumerate(chains):
    for t,(I,r,c) in enumerate(ch):
        for f in r:
            if f in TI: continue
            (fr if KIND[ci_]=='S' else to)[f]=CN[ci_]; PER.setdefault(f,t)
for f in SW: NAME[f]=fr[f]+'>'+to[f]
dl={f:int(fr[f][1:]) for f in SW if fr[f][0]=='T' and to[f][0]=='D'}; LIM=defaultdict(list)
for k in g.cb:
    r={j:v for j,v in P.J[k].items() if v}; c=[j for j in r if j in g.cloc][0]; b=[j for j in r if j!=c][0]; z,kq=g.cloc[c]; a=r[c]
    if P.cu[k]<1e19: LIM[b].append((z,kq,a,P.cu[k]-r[b]))          # switch on: a*quality <= limit
    if P.cl[k]>-1e19: LIM[b].append((z,kq,-a,r[b]-P.cl[k]))
order=sorted(g.nodes,key=lambda r:TP[r[0]][1])
def simulate(V):
    st={}
    for z,L,c0,It,up,init,C in order:
        A=np.zeros(ns)
        if init: A[g.ci[init]]+=c0
        for f,(k,v) in up.items():
            if k=='const': A[g.ci[v]]-=L[f]*V[f]
            else: A-=L[f]*V[f]*st[v]
        A=np.maximum(A,0); st[z]=A/A.sum() if A.sum()>1e-9 else (st[prev[z]] if prev[z] is not None else np.eye(ns)[g.ci[init]])
    bad=[]
    for f in dl:
        if V[f]>1e-7: bad.append((NAME[f],PER[f],round(float(V[f]),4),round(max([0]+[a*(st[z]@q[:,kq])-lim for z,kq,a,lim in LIM[SW[f]]]),5)))
    return st,sorted(bad)
def full(V):
    st,bad=simulate(V); x=np.zeros(P.n)
    for j in keep: x[j]=V[j]
    for f,b in SW.items(): x[f]=x[f] if x[f]>1e-9 else 0.; x[b]=1. if x[f]>1e-9 else 0.
    for z,L,c0,It,up,init,C in order:
        for k,c in enumerate(C): x[c]=min(max(st[z]@q[:,k],P.lb[c]),P.ub[c])
    return x,bad
def show(V):
    T=defaultdict(list)
    for f in SW:
        if V[f]>1e-6: T[NAME[f]].append((PER[f],round(float(V[f]),3)))
    print(' | '.join('%s %.3f %s'%(n,sum(a for _,a in T[n]),sorted(T[n])) for n in sorted(T)))
class Model:
    def __init__(s): s.rows=[]; s.ix={}; s.lb=[]; s.ub=[]; s.c=[]; s.it=[]
    def var(s,n,l,u,c=0.,i=0): s.ix[n]=len(s.ub); s.lb.append(l); s.ub.append(u); s.c.append(c); s.it.append(i); return n
    def row(s,l,r,u): s.rows.append((l,r,u))
    def solve(s,tl,seed=1,threads=1,log=None,gap=1e-5,lp=False,start=None,**o):
        h=highspy.Highs(); m=highspy.HighsLp(); m.num_col_=len(s.ub); m.num_row_=len(s.rows); m.col_cost_=np.array(s.c); m.col_lower_=np.array(s.lb,float); m.col_upper_=np.array(s.ub,float); m.sense_=highspy.ObjSense.kMaximize; m.row_lower_=np.array([a for a,_,_ in s.rows],float); m.row_upper_=np.array([b for _,_,b in s.rows],float); st=[0]; I=[]; V=[]
        for _,r,_ in s.rows:
            for j,v in r.items(): I.append(s.ix[j]); V.append(v)
            st.append(len(I))
        m.a_matrix_.format_=highspy.MatrixFormat.kRowwise; m.a_matrix_.start_=np.array(st); m.a_matrix_.index_=np.array(I); m.a_matrix_.value_=np.array(V,float)
        if not lp: m.integrality_=[highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in s.it]
        h.setOptionValue('output_flag',False); h.passModel(m)
        for k,v in dict(threads=threads,time_limit=float(tl),random_seed=seed,mip_rel_gap=gap,**o).items(): h.setOptionValue(k,v)
        if log: h.setOptionValue('output_flag',True); h.setOptionValue('log_to_console',False); h.setOptionValue('log_file',log)
        if start is not None:
            so=highspy.HighsSolution(); so.col_value=list(start); h.setSolution(so)
        h.run(); i=h.getInfo(); x=np.array(h.getSolution().col_value) if i.primal_solution_status==2 else None; s.h=h; return h.modelStatusToString(h.getModelStatus()),i.objective_function_value,(i.mip_dual_bound if not lp else i.objective_function_value),x
    def flows(s,x): return {j:float(x[s.ix[j]]) for j in keep}
def flowmodel(E=None,counters=True,ub0=()):
    """E: tanks that may deliver (None: all)"""
    m=Model(); off={f for f,z in dl.items() if E is not None and z not in E}|set(ub0); offb={SW[f] for f in off}
    for j in keep: m.var(j,float(P.lb[j]),0. if j in off or j in offb else float(P.ub[j]),float(P.g.get(j,0.)),int(j in g.B))
    for z in nd: m.var(('y',z),0.,1.,0.,1)
    m.rows+=base; m.off=off
    if not counters: return m
    def cnt(n,bs,lo=0): m.var(n,float(lo),float(len(bs)),0.,1); d={b:-1. for b in bs}; d[n]=1.; m.row(0.,d,0.)
    for ci_,ch in enumerate(chains):
        acc=[]; tot=0.; dst=defaultdict(list)
        for t,(I,r,c) in enumerate(ch):
            fl=[f for f in r if f not in TI and f not in off]; tot+=c; acc+=[SW[f] for f in fl]; need=tot-P.ub[I] if KIND[ci_]=='S' else -tot
            for f in fl: dst[NAME[f]].append(SW[f])
            cnt(('pre',ci_,t),list(acc),max(0,math.ceil(need-1e-6)))
        for n,bs in dst.items(): cnt(('dst',ci_,n),bs)
    for z in range(NT): cnt(('tin',z),[SW[f] for f in own if f not in off and to[f]=='T%d'%z and fr[f][0]=='T'])
    return m
def addcomp(m,E,seg=None,pair=True,inv=True,keepmix=True):
    """component envelopes for the tanks E.  seg: {(tank,period): inner break points of the inventory}.  pair: own component flow for each transfer between tanks of E, else only the sums per period"""
    act=[r for r in order if TP[r[0]][0] in E]; cs=range(ns); seg=seg or {}; Ob=defaultdict(dict); Rb=defaultdict(dict)
    for z,L,c0,It,up,init,C in act:
        for i in cs: m.var(('p',z,i),0.,1.)
        m.row(1.,{('p',z,i):1. for i in cs},1.)
    if keepmix:            # nothing received in the period: the mixture stays the same (an empty tank keeps the old shares by definition)
        for z,L,c0,It,up,init,C in act:
            for i in cs:
                if prev[z] is None: v=float(g.ci[init]==i); m.row(-1e30,{('p',z,i):1.,('y',z):-1.},v); m.row(v,{('p',z,i):1.,('y',z):1.},1e30)
                else: m.row(-1e30,{('p',z,i):1.,('p',prev[z],i):-1.,('y',z):-1.},0.); m.row(0.,{('p',z,i):1.,('p',prev[z],i):-1.,('y',z):1.},1e30)
    def flow(n,fl,z,u):
        for i in cs: m.var((n,i),0.,u)
        d={(n,i):1. for i in cs}; d.update({f:-1. for f in fl}); m.row(0.,d,0.)
        if z is not None:
            for i in cs: m.row(-1e30,{(n,i):1.,('p',z,i):-u},0.); d={(n,i):1.,('p',z,i):-u}; d.update({f:-1. for f in fl}); m.row(-u,d,1e30)
    for z,L,c0,It,up,init,C in act:
        flow(('I',It),[It],z,float(P.ub[It])); br=seg.get(TP[z])
        if br:
            b=[0.]+sorted(br)+[float(P.ub[It])]; K=range(len(b)-1)
            for k in K: m.var(('d',z,k),0.,1.,0.,1)
            m.row(1.,{('d',z,k):1. for k in K},1.); d={('d',z,k):b[k+1] for k in K}; d[It]=-1.; m.row(0.,d,1e30); d={('d',z,k):-b[k] for k in K}; d[It]=1.; m.row(0.,d,1e30)
            for k in K:
                for i in cs: m.var(('pd',z,k,i),0.,1.)
                d={('pd',z,k,i):1. for i in cs}; d['d',z,k]=-1.; m.row(0.,d,0.)
            for i in cs:
                d={('pd',z,k,i):1. for k in K}; d['p',z,i]=-1.; m.row(0.,d,0.); d={('pd',z,k,i):b[k+1] for k in K}; d[('I',It),i]=-1.; m.row(0.,d,1e30); d={('pd',z,k,i):-b[k] for k in K}; d[('I',It),i]=1.; m.row(0.,d,1e30)
    for z,L,c0,It,up,init,C in act:
        e=[{(('I',It),i):1.} for i in cs]; oth=defaultdict(list); rin=[]; t=TP[z][1]
        for f,(k,v) in up.items():
            if f in m.off: continue
            if k=='const': i=g.ci[v]; e[i][f]=e[i].get(f,0.)+L[f]
            elif f in Iv:
                for i in cs: e[i][(('I',f),i)]=-1.
            elif L[f]>0:
                if f in dl or (pair and int(to[f][1:]) in E):
                    if (('F',f),0) not in m.ix: flow(('F',f),[f],v,1.)
                    for i in cs: e[i][(('F',f),i)]=1.
                else: oth[v].append(f)
            else:
                if pair and int(fr[f][1:]) in E:
                    if (('F',f),0) not in m.ix: flow(('F',f),[f],v,1.)
                    for i in cs: e[i][(('F',f),i)]=-1.
                else: rin.append(f)
        for v,fl in oth.items():
            flow(('O',z),fl,v,2.0); Ob[t][z]=1
            for i in cs: e[i][(('O',z),i)]=1.
        if rin:
            flow(('R',z),rin,None,2.0); Rb[t][z]=1
            for i in cs: e[i][(('R',z),i)]=-1.
        for i in cs: c=c0 if init and g.ci[init]==i else 0.; m.row(c,e[i],c)
    if len(E)==NT and not pair:      # everything that leaves tanks arrives in tanks
        for t in Ob:
            for i in cs: d={(('O',z),i):1. for z in Ob[t]}; d.update({(('R',z),i):-1. for z in Rb[t]}); m.row(0.,d,0.)
    for f in dl:
        if dl[f] in E and f not in m.off and (('F',f),0) in m.ix:
            b=SW[f]
            for z,kq,a,lim in LIM[b]:
                w={i:a*q[i,kq]-lim for i in cs}; M_=max(w.values()); w={i:v for i,v in w.items() if abs(v)>1e-12}
                if M_>1e-12:
                    d={('p',z,i):v for i,v in w.items()}; d[b]=M_; m.row(-1e30,d,M_); m.row(-1e30,{(('F',f),i):v for i,v in w.items()},0.)
                    if inv: It_=nd[z][3]; d={(('I',It_),i):v for i,v in w.items()}; d[b]=2*M_; m.row(-1e30,d,2*M_)
    return m
def addgrp(m,E,KN,pair=True,inv=True,keepmix=True):
    """as addcomp, but only the components KN one by one; all others together as o, with the smallest coefficient of each limit (a relaxation).  seg: {(tank,period): inner break points of the inventory}.  pair: own component flow for each transfer between tanks of E, else only the sums per period"""
    seg={}; KN=sorted(set(KN)|{ini[z][0] for z in E}); OT=[i for i in range(ns) if i not in KN]; cs=KN+['o']; cm=lambda i: i if i in KN else 'o'; act=[r for r in order if TP[r[0]][0] in E]; Ob=defaultdict(dict); Rb=defaultdict(dict)
    for z,L,c0,It,up,init,C in act:
        for i in cs: m.var(('p',z,i),0.,1.)
        m.row(1.,{('p',z,i):1. for i in cs},1.)
    if keepmix:            # nothing received in the period: the mixture stays the same (an empty tank keeps the old shares by definition)
        for z,L,c0,It,up,init,C in act:
            for i in cs:
                if prev[z] is None: v=float(cm(g.ci[init])==i); m.row(-1e30,{('p',z,i):1.,('y',z):-1.},v); m.row(v,{('p',z,i):1.,('y',z):1.},1e30)
                else: m.row(-1e30,{('p',z,i):1.,('p',prev[z],i):-1.,('y',z):-1.},0.); m.row(0.,{('p',z,i):1.,('p',prev[z],i):-1.,('y',z):1.},1e30)
    def flow(n,fl,z,u):
        for i in cs: m.var((n,i),0.,u)
        d={(n,i):1. for i in cs}; d.update({f:-1. for f in fl}); m.row(0.,d,0.)
        if z is not None:
            for i in cs: m.row(-1e30,{(n,i):1.,('p',z,i):-u},0.); d={(n,i):1.,('p',z,i):-u}; d.update({f:-1. for f in fl}); m.row(-u,d,1e30)
    for z,L,c0,It,up,init,C in act:
        flow(('I',It),[It],z,float(P.ub[It])); br=seg.get(TP[z])
        if br:
            b=[0.]+sorted(br)+[float(P.ub[It])]; K=range(len(b)-1)
            for k in K: m.var(('d',z,k),0.,1.,0.,1)
            m.row(1.,{('d',z,k):1. for k in K},1.); d={('d',z,k):b[k+1] for k in K}; d[It]=-1.; m.row(0.,d,1e30); d={('d',z,k):-b[k] for k in K}; d[It]=1.; m.row(0.,d,1e30)
            for k in K:
                for i in cs: m.var(('pd',z,k,i),0.,1.)
                d={('pd',z,k,i):1. for i in cs}; d['d',z,k]=-1.; m.row(0.,d,0.)
            for i in cs:
                d={('pd',z,k,i):1. for k in K}; d['p',z,i]=-1.; m.row(0.,d,0.); d={('pd',z,k,i):b[k+1] for k in K}; d[('I',It),i]=-1.; m.row(0.,d,1e30); d={('pd',z,k,i):-b[k] for k in K}; d[('I',It),i]=1.; m.row(0.,d,1e30)
    for z,L,c0,It,up,init,C in act:
        e={i:{(('I',It),i):1.} for i in cs}; oth=defaultdict(list); rin=[]; t=TP[z][1]
        for f,(k,v) in up.items():
            if f in m.off: continue
            if k=='const': i=cm(g.ci[v]); e[i][f]=e[i].get(f,0.)+L[f]
            elif f in Iv:
                for i in cs: e[i][(('I',f),i)]=-1.
            elif L[f]>0:
                if f in dl or (pair and int(to[f][1:]) in E):
                    if (('F',f),cs[0]) not in m.ix: flow(('F',f),[f],v,1.)
                    for i in cs: e[i][(('F',f),i)]=1.
                else: oth[v].append(f)
            else:
                if pair and int(fr[f][1:]) in E:
                    if (('F',f),cs[0]) not in m.ix: flow(('F',f),[f],v,1.)
                    for i in cs: e[i][(('F',f),i)]=-1.
                else: rin.append(f)
        for v,fl in oth.items():
            flow(('O',z),fl,v,2.0); Ob[t][z]=1
            for i in cs: e[i][(('O',z),i)]=1.
        if rin:
            flow(('R',z),rin,None,2.0); Rb[t][z]=1
            for i in cs: e[i][(('R',z),i)]=-1.
        for i in cs: c=c0 if init and cm(g.ci[init])==i else 0.; m.row(c,e[i],c)
    if len(E)==NT and not pair:      # everything that leaves tanks arrives in tanks
        for t in Ob:
            for i in cs: d={(('O',z),i):1. for z in Ob[t]}; d.update({(('R',z),i):-1. for z in Rb[t]}); m.row(0.,d,0.)
    for f in dl:
        if dl[f] in E and f not in m.off and (('F',f),cs[0]) in m.ix:
            b=SW[f]
            for z,kq,a,lim in LIM[b]:
                w={i:(a*q[i,kq]-lim if i!='o' else min(a*q[k,kq]-lim for k in OT)) for i in cs}; M_=max(w.values()); w={i:v for i,v in w.items() if abs(v)>1e-12}
                if M_>1e-12:
                    d={('p',z,i):v for i,v in w.items()}; d[b]=M_; m.row(-1e30,d,M_); m.row(-1e30,{(('F',f),i):v for i,v in w.items()},0.)
                    if inv: It_=nd[z][3]; d={(('I',It_),i):v for i,v in w.items()}; d[b]=2*M_; m.row(-1e30,d,2*M_)
    return m
def lumped(m,E,seg=None):
    """contents: tanks of E with all components; every other tank y with the lumps own lot, supplies, 'o' (rest: free mixture).  A transfer y -> E carries the shares of y; its part 'o' may be any mixture"""
    seg=seg or {}; KN=sorted(set(SUP)|{ini[z][0] for z in E}); OT=[i for i in range(ns) if i not in KN]; Lp={y:[ini[y][0]]+KN+['o'] for y in range(NT) if y not in E}; assert all(y in ini for y in range(NT))
    CS={z:(list(range(ns)) if TP[z][0] in E else Lp[TP[z][0]]) for z in nd}
    for r in order:
        z=r[0]; cs=CS[z]
        for i in cs: m.var(('p',z,i),0.,1.)
        m.row(1.,{('p',z,i):1. for i in cs},1.)
        for i in cs:
            if prev[z] is None: v=float(g.ci[r[5]]==i); m.row(-1e30,{('p',z,i):1.,('y',z):-1.},v); m.row(v,{('p',z,i):1.,('y',z):1.},1e30)
            else: m.row(-1e30,{('p',z,i):1.,('p',prev[z],i):-1.,('y',z):-1.},0.); m.row(0.,{('p',z,i):1.,('p',prev[z],i):-1.,('y',z):1.},1e30)
    def flow(n,fl,z,u,cs):
        for i in cs: m.var((n,i),0.,u)
        d={(n,i):1. for i in cs}; d.update({f:-1. for f in fl}); m.row(0.,d,0.)
        if z is not None:
            for i in cs: m.row(-1e30,{(n,i):1.,('p',z,i):-u},0.); d={(n,i):1.,('p',z,i):-u}; d.update({f:-1. for f in fl}); m.row(-u,d,1e30)
    for z,L,c0,It,up,init,C in order:
        cs=CS[z]; flow(('I',It),[It],z,float(P.ub[It]),cs); br=seg.get(TP[z])
        if br:
            b=[0.]+sorted(br)+[float(P.ub[It])]; K=range(len(b)-1)
            for k in K: m.var(('d',z,k),0.,1.,0.,1)
            m.row(1.,{('d',z,k):1. for k in K},1.); d={('d',z,k):b[k+1] for k in K}; d[It]=-1.; m.row(0.,d,1e30); d={('d',z,k):-b[k] for k in K}; d[It]=1.; m.row(0.,d,1e30)
            for k in K:
                for i in cs: m.var(('pd',z,k,i),0.,1.)
                d={('pd',z,k,i):1. for i in cs}; d['d',z,k]=-1.; m.row(0.,d,0.)
            for i in cs:
                d={('pd',z,k,i):1. for k in K}; d['p',z,i]=-1.; m.row(0.,d,0.); d={('pd',z,k,i):b[k+1] for k in K}; d[('I',It),i]=-1.; m.row(0.,d,1e30); d={('pd',z,k,i):-b[k] for k in K}; d[('I',It),i]=1.; m.row(0.,d,1e30)
    Ob=defaultdict(list); Rb=defaultdict(list); Cb=defaultdict(list); Ot=defaultdict(list); Ofl=defaultdict(list)
    for z,L,c0,It,up,init,C in order:
        cs=CS[z]; zE=TP[z][0] in E; e={i:{(('I',It),i):1.} for i in cs}; oth=defaultdict(list); rin=[]; lump=[]
        for f,(k,v) in up.items():
            if f in m.off: continue
            if k=='const': i=g.ci[v]; i=i if i in e else 'o'; e[i][f]=e[i].get(f,0.)+L[f]
            elif f in Iv:
                for i in cs: e[i][(('I',f),i)]=-1.
            elif L[f]>0:          # leaves z with the shares of the previous state v
                if f in dl and not zE: raise ValueError('delivery of a tank outside E')
                if f in dl or int(to[f][1:]) in E:
                    if (('F',f),cs[0]) not in m.ix: flow(('F',f),[f],v,1.,cs)
                    for i in cs: e[i][(('F',f),i)]=1.
                else: oth[v].append(f)
            else:
                y=int(fr[f][1:])
                if zE:
                    c2=CS[v] if False else (list(range(ns)) if y in E else Lp[y]); src=nd[z]; v2=[r[4][f][1] for r in g.nodes if f in r[1] and r[1][f]>0]
                    vs=v2[0] if r_const(f) is None else None
                    if vs is None: i=r_const(f); e[i][f]=e[i].get(f,0.)-1.; continue        # first period: the transfer carries the initial lot
                    if (('F',f),c2[0]) not in m.ix: flow(('F',f),[f],vs,1.,c2)
                    for i in c2:
                        if i=='o': lump.append((('F',f),'o'))
                        else: e[i][(('F',f),i)]=-1.
                else: rin.append(f)
        for v,fl in oth.items():
            flow(('O',z),fl,v,2.0,cs); Ob[TP[z][1]].append((('O',z),cs)); Ofl[TP[z][1]].append(fl)
            for i in cs: e[i][(('O',z),i)]=1.
        if rin:
            flow(('R',z),rin,None,2.0,cs); Rb[TP[z][1]].append((('R',z),cs)); cf=defaultdict(int)
            for f in rin:
                if r_const(f) is not None: Cb[TP[z][1]].append(f)
            for i in cs: e[i][(('R',z),i)]=-1.
        if lump:
            for i in OT: m.var((('R',z),i),0.,2.0); e[i][(('R',z),i)]=-1.; Ot[i].append((('R',z),i))
            d={(('R',z),i):1. for i in OT}; d.update({l:-1. for l in lump}); m.row(0.,d,0.)
        for i in cs: c=c0 if init and g.ci[init]==i else 0.; m.row(c,e[i],c)
    for tt in Rb:            # every known component that arrives in tanks outside E by transfers has left some tank in the same period
        for i in KN:
            d={(n,i):1. for n,cs in Rb[tt]}; d.update({(n,i):-1. for n,cs in Ob[tt] if i in cs}); c=0.
            for f in SW:         # first period: transfers with the initial lot (they are no component flows)
                if f not in m.off and r_const(f)==i and fr[f][0]=='T' and to[f][0]=='T' and PER[f]==tt and int(to[f][1:]) not in E and not any(f in fl_ for fl_ in Ofl[tt]): d[f]=d.get(f,0.)-1.
            m.row(0.,d,0.)
    for i in Ot:            # other lots can enter E at most once per unit: amount of the lot (returns out of E would need E -> y -> E, counted by the known components only for the lots of E)
        pass
    for f in dl:
        if dl[f] in E and f not in m.off and (('F',f),0) in m.ix:
            b=SW[f]
            for z,kq,a,lim in LIM[b]:
                cs=CS[z]; w={i:a*q[i,kq]-lim for i in cs}; M_=max(w.values()); w={i:v for i,v in w.items() if abs(v)>1e-12}
                if M_>1e-12: d={('p',z,i):v for i,v in w.items()}; d[b]=M_; m.row(-1e30,d,M_); m.row(-1e30,{(('F',f),i):v for i,v in w.items()},0.); It_=nd[z][3]; d={(('I',It_),i):v for i,v in w.items()}; d[b]=2*M_; m.row(-1e30,d,2*M_)
    return m
_rc={}
def r_const(f):
    """component of a transfer whose quality is a constant (first period), else None"""
    if f not in _rc:
        o=[r[4][f] for r in g.nodes if f in r[1]]; c=[v for k,v in o if k=='const']; _rc[f]=g.ci[c[0]] if c else None
    return _rc[f]
def lagcheck(m,V):
    """the known point V satisfies all rows of the model m (largest violation); needs the names of the columns"""
    st,_=simulate(V); x={}
    for j in keep: x[j]=V[j]
    for f,b in SW.items(): x[b]=1. if V[f]>1e-9 else 0.
    for z,L,*_ in g.nodes: x['y',z]=float(any(V[f]>1e-9 for f in L if L[f]<0 and f not in Iv))
    return x,st
def total(V): return sum(v*V[j] for j,v in P.g.items() if v)
def keepbest(V,tag=''):
    """round, complete, check on the original model, keep the best point in OUT/best_NM.npy"""
    fn=OUT+'best_%s.npy'%NM; best=objective(P,np.load(fn)) if os.path.exists(fn) else -1e9; r=None
    for f in (lambda v:v,lambda v:round(v,9)):
        x,bad=full({j:f(v) for j,v in V.items()}); o,vi=objective(P,x),violation(P,x); r=(o,vi) if r is None or vi<r[1] else r
        if vi<1e-8 and o>best+1e-9: best=o; np.save(fn+'.t.npy',x); os.replace(fn+'.t.npy',fn); print('   NEW BEST POINT %.8f'%o,'violation %.1e'%vi,tag,flush=True)
    return r
