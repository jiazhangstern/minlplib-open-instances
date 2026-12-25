"""mass-only relaxation (no composition, no quality) of a layered mpbp instance as a MILP.  python work/mass.py NN SECONDS SEED [ev] [dem] [lp]
ev: supply events as commodities; dem: minimum deliveries as commodities; quality is ignored, so the optimum is an upper bound of the instance"""
import os,sys,time; sys.path[:0]=['work','.']
from mpc import *
import highspy, numpy as np
class H:
    """small row/column collector for HiGHS"""
    def __init__(s): s.c=[];s.l=[];s.u=[];s.I=[];s.rl=[];s.ru=[];s.st=[0];s.ix=[];s.v=[];s.nm=[]
    def var(s,l,u,c=0.,I=0,nm=''): s.c.append(c);s.l.append(l);s.u.append(u);s.I.append(I);s.nm.append(nm);return len(s.c)-1
    def row(s,d,l,u):
        q={}
        for j,a in d: q[j]=q.get(j,0.)+a
        for j,a in q.items():
            if a: s.ix.append(j);s.v.append(a)
        s.st.append(len(s.ix));s.rl.append(l);s.ru.append(u)
    def model(s,relax=False):
        h=highspy.Highs(); lp=highspy.HighsLp(); lp.num_col_=len(s.c); lp.num_row_=len(s.rl); lp.col_cost_=np.array(s.c); lp.col_lower_=np.array(s.l,float); lp.col_upper_=np.array(s.u,float); lp.row_lower_=np.array(s.rl,float); lp.row_upper_=np.array(s.ru,float)
        lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=np.array(s.st,np.int32); lp.a_matrix_.index_=np.array(s.ix,np.int32); lp.a_matrix_.value_=np.array(s.v); lp.sense_=highspy.ObjSense.kMaximize
        if not relax: lp.integrality_=[highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in s.I]
        h.passModel(lp); return h
inf=highspy.kHighsInf
def build(cm,ev=False,dem=False,cut=None,comp=False,src=False,pp=False):
    m=H(); D,P,T=cm.D,cm.P,cm.T; E=earliest(cm); Lt=latest(cm); keep=[]
    for i,a in enumerate(cm.arcs):
        s,d,t=a[1],a[2],a[3]
        if a[6]<=0 or a[6]<a[5]: continue
        if s in D.S:
            if D.sup[s,t]>0: keep.append(i)
        elif t>=E[s]+1:
            if d in cm.B and t>Lt[d] and not os.environ.get("LATE"): continue
            keep.append(i)
    f={i:m.var(0,cm.arcs[i][6],cm.c[i],0,'f%d'%i) for i in keep}; z={i:m.var(0,1,cm.cb[i],1,'z%d'%i) for i in keep}; IN={};OUT={}
    for i in keep: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    y={(b,t):m.var(0,1 if IN.get((b,t)) else 0,0,1,'y') for b in cm.B for t in range(E[b],T)}; I={(b,t):m.var(0,cm.cap[b,t],0,0,'I') for b in cm.B for t in range(E[b],T)}
    for i in keep:
        a=cm.arcs[i]; b,d,t=a[1],a[2],a[3]; m.row([(f[i],1),(z[i],-a[6])],-inf,0); m.row([(f[i],1),(z[i],-a[5])],0,inf)
        if d in cm.B: m.row([(z[i],1),(y[d,t],-1)],-inf,0)
        if b in cm.B: m.row([(z[i],1)]+([(y[b,t],1)] if (b,t) in y else []),-inf,1)
    for s in cm.S:
        for t in range(T):
            if D.sup[s,t]>0: m.row([(f[i],1) for i in OUT[s,t]],D.sup[s,t],D.sup[s,t]); m.row([(z[i],1) for i in OUT[s,t]],1,inf)
    for b in cm.B:
        for t in range(E[b],T):
            In=IN.get((b,t),[]); Out=OUT.get((b,t),[]); pr=t>E[b]; m.row([(I[b,t],1)]+([(I[b,t-1],-1)] if pr else [])+[(f[i],-1) for i in In]+[(f[i],1) for i in Out],0,0)
            if In: m.row([(f[i],1) for i in In]+[(y[b,t],-min(cm.cap[b,t],sum(cm.arcs[i][6] for i in In)))],-inf,0)
            if Out: m.row([(f[i],1) for i in Out]+[(y[b,t],cm.cap[b,t-1])],-inf,cm.cap[b,t-1]); m.row([(f[i],1) for i in Out]+[(I[b,t-1],-1)],-inf,0)
    DEM=[]
    for d in cm.Dn:
        for t in range(T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=IN.get((d,t),[]); assert P.g.get(j,0)==0
            if L: m.row([(f[i],1) for i in L],P.lb[j] if P.lb[j]>0 else -inf,P.ub[j])
            if P.lb[j]>0: m.row([(z[i],1) for i in L],1,inf); DEM.append((d,t,P.lb[j]))
    if ev:
        KK=[(s,t) for s in cm.S for t in range(T) if D.sup[s,t]>0]; sp=[float(D.sup[k]) for k in KK]; h={}; HH={}; ar={}; succ={}
        for i in keep:
            a=cm.arcs[i]
            if a[1] in cm.B and a[2] in cm.B: succ.setdefault(a[1],set()).add(a[2])
        for k,(s0,t0) in enumerate(KK):
            q=[(cm.arcs[i][2],t0) for i in OUT[s0,t0]]
            while q:
                b,t=q.pop(0)
                if (k,b) in ar and ar[k,b]<=t: continue
                ar[k,b]=t; q+=[(d,t+1) for d in succ.get(b,())]
        for i in keep:
            a=cm.arcs[i]
            if a[1] not in cm.B: continue
            L=[k for k in range(len(KK)) if ar.get((k,a[1]),99)<a[3]]
            for k in L: U=min(sp[k],a[6]); h[i,k]=m.var(0,U); m.row([(h[i,k],1),(z[i],-U)],-inf,0)
            m.row([(h[i,k],1) for k in L]+[(f[i],-1)],0,0)
        for b in cm.B:
            for k in range(len(KK)):
                if (k,b) not in ar: continue
                U0=min(sp[k],cm.cap[b,0])
                for t in range(max(ar[k,b],E[b]),T):
                    HH[b,k,t]=m.var(0,U0); In=[(f[i] if cm.arcs[i][1]==KK[k][0] else h[i,k]) for i in IN.get((b,t),[]) if (i,k) in h or (cm.arcs[i][1],t)==KK[k]]; Out=[h[i,k] for i in OUT.get((b,t),[]) if (i,k) in h]
                    m.row([(HH[b,k,t],1)]+([(HH[b,k,t-1],-1)] if (b,k,t-1) in HH else [])+[(v,-1) for v in In]+[(v,1) for v in Out],0,0)
                    if In: m.row([(v,1) for v in In]+[(y[b,t],-U0)],-inf,0)
                    if Out: m.row([(v,1) for v in Out]+[(y[b,t],U0)],-inf,U0)
        m.h=h; m.KK=KK
        if comp:      # source shares satisfy the customer limits on every delivery arc (linear, necessary)
            for i in keep:
                a=cm.arcs[i]
                if a[2] in cm.Dn:
                    for r in cm.cuts[a[2]]: m.row([(h[i,k],float(r[cm.S.index(KK[k][0])])) for k in range(len(KK)) if (i,k) in h],-inf,0)
    if dem:
        w={}
        for e,(d,te,lb) in enumerate(DEM):
            for i in keep:
                a=cm.arcs[i]
                if a[2]==d and a[3]==te or a[2] in cm.B and a[3]<te: U=min(lb,a[6]); w[i,e]=m.var(0,U); m.row([(w[i,e],1),(z[i],-U)],-inf,0)
            m.row([(w[i,e],1) for i in IN[d,te]],lb,lb)
            for b in cm.B:
                pv=None
                for t in range(E[b],te+1):
                    In=[w[i,e] for i in IN.get((b,t),[]) if (i,e) in w] if t<te else []; Out=[w[i,e] for i in OUT.get((b,t),[]) if (i,e) in w]
                    v=m.var(0,min(lb,cm.cap[b,t]) if t<te else 0.); m.row([(v,1)]+([(pv,-1)] if pv is not None else [])+[(q,-1) for q in In]+[(q,1) for q in Out],0,0)
                    if In: m.row([(q,1) for q in In]+[(y[b,t],-lb)],-inf,0)
                    if Out: m.row([(q,1) for q in Out]+[(y[b,t],lb)] if (b,t) in y else [(q,1) for q in Out],-inf,lb); 
                    if Out and pv is not None: m.row([(q,1) for q in Out]+[(pv,-1)],-inf,0)
                    pv=v
        for i in keep:
            L=[w[i,e] for e in range(len(DEM)) if (i,e) in w]
            if L: m.row([(v,1) for v in L]+[(f[i],-1)],-inf,0)
    if src:      # one commodity per source, with the customer limits on every delivery and on the content of the tank at that time (linear, necessary)
        R=len(cm.S); g={i:[m.var(0,cm.arcs[i][6]) for s in range(R)] for i in keep if cm.arcs[i][1] in cm.B}; A={(b,s,t):m.var(0,cm.cap[b,t]) for b in cm.B for t in range(E[b],T) for s in range(R)}
        for i in g:
            a=cm.arcs[i]; b,d,t=a[1],a[2],a[3]; m.row([(v,1) for v in g[i]]+[(f[i],-1)],0,0)
            if d in cm.Dn:
                for r in cm.cuts[d]:
                    M=max(map(float,r)); m.row([(g[i][s],float(r[s])) for s in range(R)],-inf,0); m.row([(A[b,s,t-1],float(r[s])) for s in range(R)]+[(z[i],M*cm.cap[b,t-1])],-inf,M*cm.cap[b,t-1])
        for b in cm.B:
            for t in range(E[b],T):
                m.row([(A[b,s,t],1) for s in range(R)]+[(I[b,t],-1)],0,0)
                for s in range(R):
                    e=[(g[i][s],-1) for i in IN.get((b,t),[]) if i in g]+[(f[i],-1) for i in IN.get((b,t),[]) if cm.arcs[i][1]==cm.S[s]]+[(g[i][s],1) for i in OUT.get((b,t),[])]
                    m.row([(A[b,s,t],1)]+([(A[b,s,t-1],-1)] if t>E[b] else [])+e,0,0)
                    if t>E[b] and OUT.get((b,t)): m.row([(g[i][s],1) for i in OUT[b,t]]+[(A[b,s,t-1],-1)],-inf,0)
        m.g=g; m.A=A
        if pp:      # tank compositions with McCormick rows
            p={(b,s,t):m.var(0,1) for b in cm.B for t in range(E[b],T) for s in range(R)}
            for b in cm.B:
                for t in range(E[b],T):
                    m.row([(p[b,s,t],1) for s in range(R)],1,1); C=cm.cap[b,t]
                    for s in range(R):
                        m.row([(A[b,s,t],1),(p[b,s,t],-C)],-inf,0); m.row([(A[b,s,t],1),(I[b,t],-1),(p[b,s,t],-C)],-C,inf)
                        if t>E[b]: m.row([(p[b,s,t],1),(p[b,s,t-1],-1),(y[b,t],-1)],-inf,0); m.row([(p[b,s,t-1],1),(p[b,s,t],-1),(y[b,t],-1)],-inf,0)
            for i in g:
                a=cm.arcs[i]; b,d,t=a[1],a[2],a[3]; U=a[6]
                for s in range(R): m.row([(g[i][s],1),(p[b,s,t-1],-U)],-inf,0); m.row([(g[i][s],1),(f[i],-1),(p[b,s,t-1],-U)],-U,inf)
                if d in cm.Dn:
                    for r in cm.cuts[d]: M=max(map(float,r)); m.row([(p[b,s,t-1],float(r[s])) for s in range(R)]+[(z[i],M)],-inf,M)
            m.p=p
    m.f=f;m.z=z;m.y=y;m.keep=keep; return m
if __name__=='__main__':
    n,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); o=sys.argv[4:]; cm=CM('mpbp_'+n); t0=time.time(); m=build(cm,'ev' in o,'dem' in o,None,'comp' in o,'src' in o,'pp' in o); h=m.model('lp' in o); h.setOptionValue('time_limit',tl); h.setOptionValue('random_seed',seed); h.setOptionValue('threads',1); h.setOptionValue('log_to_console','v' in o)
    if 'lp' in o: h.setOptionValue('solver','ipm'); 
    h.run(); inf_=h.getInfo(); print('mpbp_'+n,o,'cols',len(m.c),'rows',len(m.rl),h.modelStatusToString(h.getModelStatus()),'obj %.3f'%inf_.objective_function_value,'bound %.3f'%(inf_.mip_dual_bound if 'lp' not in o else inf_.objective_function_value),'%.0fs'%(time.time()-t0),flush=True)
    if 'lp' not in o:
        x=np.array(h.getSolution().col_value); print('transfers',sum(x[m.z[i]]>.5 for i in m.keep)); os.makedirs('runs',exist_ok=True); np.savez('runs/mass_%s_%d%s.npz'%(n,seed,''.join(o)),f=[x[m.f[i]] if i in m.f else 0 for i in range(len(cm.arcs))],z=[x[m.z[i]] if i in m.z else 0 for i in range(len(cm.arcs))])
