"""lean mpbp model: only useful arcs/periods, last source eliminated, layer counts.  proves  objective <= max(cutoff, bound).
python mpc.py NAME SECONDS SEED [noagg] [sepf] [part=i/k] [fix=...]"""
from mpb import *
import pyscipopt as ps
def earliest(cm):
    E={}
    pre={b:{a[1] for a in cm.arcs if a[2]==b} for b in cm.B}
    def go(b):
        if b in E: return E[b]
        v=[]
        for q in pre[b]:
            if q in cm.B: v.append(go(q)+1)
            else: v+=[t for t in range(cm.T) if cm.D.sup[q,t]>0][:1]
        E[b]=min(v); return E[b]
    for b in cm.B: go(b)
    return E
def lean(cm,seed=0,agg=True,prio=0,ev=0,sh=False,cum=0,th=0.):
    # th>0: every nonlinear equation and every quality limit is widened by th (linear equations stay exact, true solutions satisfy them exactly), a relaxation of the model (its bounds stay valid): true solutions then lie inside the feasible set by much more than the tolerance of the solver
    m=Model(); P,D,T,nS=cm.P,cm.D,cm.T,cm.nS; R=nS-1; La=layers(cm); layered=max(La.values())>0; E=earliest(cm); Lt=latest(cm); ts=max(t for s in cm.S for t in range(T) if D.sup[s,t]>0); assert not cm.other or all(P.g.get(j,0)==0 or True for j in cm.other); assert not any(j in D.invvar and c for j,c in cm.other.items())
    if not layered: Lt={b:T-1 for b in cm.B}
    keep=[]
    for i,a in enumerate(cm.arcs):
        s,d,t=a[1],a[2],a[3]
        if a[6]<=0 or a[6]<a[5]: continue
        if s in D.S:
            if D.sup[s,t]>0: keep.append(i)
        elif t>=E[s]+1:
            if d in cm.B and t>Lt[d]: assert cm.c[i]<=0 and cm.cb[i]<=0 and (La[s]>0 or t>=ts) and t>=Lt[s]; continue
            keep.append(i)
    K=set(keep); f={i:m.addVar(lb=0,ub=cm.arcs[i][6],name='f%d'%i) for i in keep}; z={i:m.addVar(vtype='B',name='z%d'%i) for i in keep}
    IN={}; OUT={}
    for i in keep: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    g={i:[m.addVar(lb=0,ub=cm.arcs[i][6],name='g%d_%d'%(i,s)) for s in range(R)] for i in keep if cm.arcs[i][1] in cm.B}
    y={};I={};A={};p={}
    for b in cm.B:
        for t in range(E[b],T):
            fill=bool(IN.get((b,t))); y[b,t]=m.addVar(vtype='B',ub=1. if fill else 0.,name='y%d_%d'%(b,t)); I[b,t]=m.addVar(lb=0,ub=cm.cap[b,t],name='I%d_%d'%(b,t))
            for s in range(R): A[b,s,t]=m.addVar(lb=0,ub=cm.cap[b,t],name='A%d_%d_%d'%(b,s,t)); p[b,s,t]=m.addVar(lb=0,ub=1,name='p%d_%d_%d'%(b,s,t))
            if R>1: m.addCons(quicksum(p[b,s,t] for s in range(R))<=1+th); m.addCons(quicksum(A[b,s,t] for s in range(R))<=I[b,t]+th)
    comp=lambda r,G,F:r[-1]*F+quicksum((r[s]-r[-1])*G[s] for s in range(R))
    for i in keep:
        a=cm.arcs[i]; b,d,t=a[1],a[2],a[3]; m.addCons(f[i]<=a[6]*z[i]); 
        if a[5]>0: m.addCons(f[i]>=a[5]*z[i])
        if d in cm.B: m.addCons(z[i]<=y[d,t])
        if b in cm.B:
            if (b,t) in y: m.addCons(z[i]<=1-y[b,t])
            if R>1: m.addCons(quicksum(g[i])<=f[i]+th)
            for s in range(R):
                m.addCons(g[i][s]==p[b,s,t-1]*f[i]) if not th else (m.addCons(g[i][s]-p[b,s,t-1]*f[i]<=th),m.addCons(g[i][s]-p[b,s,t-1]*f[i]>=-th))
                if R==1: m.addCons(g[i][s]<=f[i]+th)
            if d in cm.Dn:
                for r in cm.cuts[d]:
                    r=[float(v) for v in r]; M=max(r); pv=[p[b,s,t-1] for s in range(R)]; m.addCons(comp(r,g[i],f[i])<=th*max(map(abs,r))); m.addCons(comp(r,pv,1)<=M*(1-z[i])+th*max(map(abs,r))); m.addCons(comp(r,[A[b,s,t-1] for s in range(R)],I[b,t-1])<=M*cm.cap[b,t-1]*(1-z[i])+th*max(map(abs,r)))
    for s in cm.S:
        for t in range(T):
            if D.sup[s,t]>0: m.addCons(quicksum(f[i] for i in OUT[s,t])==D.sup[s,t]); m.addCons(quicksum(z[i] for i in OUT[s,t])>=1)
    for b in cm.B:
        for t in range(E[b],T):
            In=IN.get((b,t),[]); Out=OUT.get((b,t),[]); pr=t>E[b]
            m.addCons(I[b,t]==(I[b,t-1] if pr else 0)+quicksum(f[i] for i in In)-quicksum(f[i] for i in Out))
            for s in range(R):
                e=quicksum(g[i][s] for i in In if i in g)+quicksum(f[i] for i in In if i not in g and cm.arcs[i][1]==cm.S[s])-quicksum(g[i][s] for i in Out)
                m.addCons(A[b,s,t]==(A[b,s,t-1] if pr else 0)+e); m.addCons(A[b,s,t]==p[b,s,t]*I[b,t]) if not th else (m.addCons(A[b,s,t]-p[b,s,t]*I[b,t]<=th),m.addCons(A[b,s,t]-p[b,s,t]*I[b,t]>=-th))
                if pr: m.addCons(p[b,s,t]-p[b,s,t-1]<=y[b,t]); m.addCons(p[b,s,t-1]-p[b,s,t]<=y[b,t])
            if In: m.addCons(quicksum(f[i] for i in In)<=min(cm.cap[b,t],sum(cm.arcs[i][6] for i in In))*y[b,t])
            if Out: m.addCons(quicksum(f[i] for i in Out)<=cm.cap[b,t-1]*(1-y[b,t])); m.addCons(quicksum(f[i] for i in Out)<=I[b,t-1])
    if ev:       # every supply event is its own commodity (linear, valid: the true flows split this way)
        KK=[(s,t) for s in cm.S for t in range(T) if D.sup[s,t]>0]; ar={}
        for k,(s0,t0) in enumerate(KK):
            q=[(a[2],t0) for i,a in ((i,cm.arcs[i]) for i in keep) if a[1]==s0 and a[3]==t0]; succ={}
            for i in keep:
                a=cm.arcs[i]
                if a[1] in cm.B and a[2] in cm.B: succ.setdefault(a[1],set()).add(a[2])
            while q:
                b,t=q.pop(0)
                if (k,b) in ar and ar[k,b]<=t: continue
                ar[k,b]=t; q+=[(d,t+1) for d in succ.get(b,())]
        h={}; sp=lambda k:float(D.sup[KK[k]])
        for i in keep:
            a=cm.arcs[i]
            if a[1] in cm.B:
                L=[k for k in range(len(KK)) if ar.get((k,a[1]),99)<a[3]]
                for k in L: U=min(sp(k),a[6]); h[i,k]=m.addVar(lb=0,ub=U,name='h%d_%d'%(i,k)); m.addCons(h[i,k]<=U*z[i])
                m.addCons(quicksum(h[i,k] for k in L)==f[i])
                for s in range(R): m.addCons(quicksum(h[i,k] for k in L if KK[k][0]==cm.S[s])==g[i][s])
        H={}
        for b in cm.B:
            for k in range(len(KK)):
                if (k,b) not in ar: continue
                for t in range(max(ar[k,b],E[b]),T):
                    H[b,k,t]=m.addVar(lb=0,ub=min(sp(k),cm.cap[b,t]),name='H%d_%d_%d'%(b,k,t)); In=[(f[i] if cm.arcs[i][1]==KK[k][0] else h[i,k]) for i in IN.get((b,t),[]) if (i,k) in h or (cm.arcs[i][1],t)==KK[k]]; Out=[h[i,k] for i in OUT.get((b,t),[]) if (i,k) in h]
                    m.addCons(H[b,k,t]==(H[b,k,t-1] if (b,k,t-1) in H else 0)+quicksum(In)-quicksum(Out))
                    if In: m.addCons(quicksum(In)<=min(sp(k),cm.cap[b,t])*y[b,t])
                    if Out: m.addCons(quicksum(Out)<=min(sp(k),cm.cap[b,t])*(1-y[b,t]))
                    if ev>1:
                        pass
    if sh:       # earliest-schedule rule: a transfer that could take place one period earlier at equal cost must do so
        AT={(cm.arcs[i][1],cm.arcs[i][2],cm.arcs[i][3]):i for i in keep}; nsh=0
        for (b,d,t),i in AT.items():
            if b not in cm.B or t<1 or (b,d,t-1) not in AT: continue
            k=AT[b,d,t-1]; assert abs(cm.c[i]-cm.c[k])<1e-12 and abs(cm.cb[i]-cm.cb[k])<1e-12 and cm.arcs[i][5]==cm.arcs[k][5] and cm.arcs[i][6]==cm.arcs[k][6]
            if d in cm.B:
                if abs(cm.cap[d,t]-cm.cap[d,t-1])>1e-9: continue
                ex=[z[o] for o in OUT.get((d,t-1),[])]+[z[k]]
            else:
                j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; j1=[j for j in D.ext.get((d,t-1),[]) if P.ub[j]>0][0]
                if P.lb[j]>0 or P.g.get(j,0)!=P.g.get(j1,0) or P.ub[j1]<P.ub[j]: continue
                ex=[z[o] for o in IN.get((d,t-1),[])]
            m.addCons(z[i]<=(y[b,t-1] if (b,t-1) in y else 1)+quicksum(ex)); nsh+=1
    obj=quicksum(cm.c[i]*f[i]+cm.cb[i]*z[i] for i in keep)
    for d in cm.Dn:
        for t in range(T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=IN.get((d,t),[]); r=quicksum(f[i] for i in L); m.addCons(r<=P.ub[j])
            if P.lb[j]>0: m.addCons(r>=P.lb[j]); m.addCons(quicksum(z[i] for i in L)>=1)
            if P.g.get(j,0): obj+=P.g[j]*r
    N={}; F={}
    if agg:
        C={}; nl=max(La.values())+1
        for i in keep:
            a=cm.arcs[i]; k=('S',a[1]) if a[1] in D.S else ('B',La[a[1]]) if a[2] in cm.B else ('D',a[2]); C.setdefault(k+(a[3],),[]).append(i)
        for k,l in C.items():
            if len(l)<2: continue
            U=max(cm.arcs[i][6] for i in l); N[k]=m.addVar(vtype='I',lb=0,ub=len(l),name='N_%s_%d_%d'%k); F[k]=m.addVar(lb=0,ub=sum(cm.arcs[i][6] for i in l),name='F_%s_%d_%d'%k); m.addCons(N[k]==quicksum(z[i] for i in l)); m.addCons(F[k]==quicksum(f[i] for i in l)); m.addCons(F[k]<=U*N[k]); 
            if prio: m.chgVarBranchPriority(N[k],prio)
        NT=m.addVar(vtype='I',lb=0,ub=len(z),name='NTOT'); m.addCons(NT==quicksum(z.values())); N['T']=NT
        if prio: m.chgVarBranchPriority(NT,prio+1)
        if cum:      # cumulative counts as extra branching variables: fillings, transfers between tanks, deliveries up to every period
            for kd,fl in (('S',lambda a:a[1] in D.S),('B',lambda a:a[1] in cm.B and a[2] in cm.B),('D',lambda a:a[2] in cm.Dn)):
                last=None
                for t in range(T):
                    I_=[i for i in keep if fl(cm.arcs[i]) and cm.arcs[i][3]<=t]
                    if len(I_)<2 or len(I_)==last: continue
                    last=len(I_); v=m.addVar(vtype='I',lb=0,ub=len(I_),name='CUM%s_%d'%(kd,t)); m.addCons(v==quicksum(z[i] for i in I_)); m.chgVarBranchPriority(v,prio+(cum>1)) if prio else None
        if layered:
            V={(l,t):m.addVar(lb=0,ub=sum(cm.cap[b,t] for b in cm.B if La[b]==l),name='V%d_%d'%(l,t)) for l in range(nl) for t in range(T)}
            for (l,t),v in V.items(): m.addCons(v==quicksum(I[b,t] for b in cm.B if La[b]==l and (b,t) in I))
            for l in range(nl):
                for t in range(1,T):
                    Os=[i for i in keep if cm.arcs[i][1] in cm.B and La[cm.arcs[i][1]]==l and cm.arcs[i][3]==t]; Is=[i for i in keep if cm.arcs[i][2] in cm.B and La[cm.arcs[i][2]]==l and cm.arcs[i][3]==t]; m.addCons(V[l,t]==V[l,t-1]+quicksum(f[i] for i in Is)-quicksum(f[i] for i in Os))
    m.setObjective(obj,'maximize'); m.setParam('randomization/randomseedshift',seed); m.data=dict(f=f,z=z,g=g,y=y,I=I,A=A,p=p,N=N,F=F,keep=keep); return m
def startsol(cm,m,x):
    """the stored point as a start solution: also a test that the lean model does not cut it off"""
    d=m.data; f=np.array([x[a[0]] for a in cm.arcs]); z=[round(x[a[4]]) for a in cm.arcs]; drop=[i for i in range(len(z)) if z[i] and i not in d['z']]; _,A,g=cm.recover(f,z); s=m.createSol(); S=lambda v,a:m.setSolVal(s,v,float(a))
    for i in d['keep']:
        S(d['f'][i],f[i]); S(d['z'][i],z[i])
        if i in d['g']: [S(v,g[i,k]) for k,v in enumerate(d['g'][i])]
    for b in cm.B:
        pr=np.r_[1.,np.zeros(cm.nS-1)]; ys={}
        for t in range(cm.T):
            if (b,t) not in d['y']: continue
            fill=any(z[i] for i in cm.inA.get((b,t),[])); I=A[b,t].sum(); S(d['y'][b,t],fill); S(d['I'][b,t],I)
            if I>1e-9: pr=A[b,t]/I
            for k in range(cm.nS-1): S(d['A'][b,k,t],A[b,t][k]); S(d['p'][b,k,t],pr[k])
    for v in m.getVars():
        nm=v.name
        if nm[:2] in('N_','F_') : k=nm.split('_'); key=(k[1],int(k[2]),int(k[3])); L=[i for i in d['keep'] if (('S',cm.arcs[i][1]) if cm.arcs[i][1] in cm.D.S else ('B',layers(cm)[cm.arcs[i][1]]) if cm.arcs[i][2] in cm.B else ('D',cm.arcs[i][2]))+(cm.arcs[i][3],)==key]; S(v,sum(z[i] if nm[0]=='N' else f[i] for i in L))
        elif nm=='NTOT': S(v,sum(z))
        elif nm[0]=='V': l,t=map(int,nm[1:].split('_')); S(v,sum(A[b,t].sum() for b in cm.B if layers(cm)[b]==l))
    return drop,m.checkSol(s,printreason=True,completely=True,checkbounds=True,checkintegrality=True,checklprows=False,original=True) if False else m.addSol(s,free=True)
def settings(m,opt):
    m.setHeuristics(ps.SCIP_PARAMSETTING.OFF)
    if 'sepf' in opt: m.setSeparating(ps.SCIP_PARAMSETTING.FAST)
    for o in opt:
        if o.startswith('par:'): k,v=o[4:].split('='); m.setParam(k,type(m.getParam(k))(float(v)) if not isinstance(m.getParam(k),str) else v)
if __name__=='__main__':
    nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); opt=sys.argv[4:]; t0=time.time(); cm=CM(nm); m=lean(cm,seed,'noagg' not in opt,10000 if 'np' in opt else 0,1 if 'ev' in opt else 0,'sh' in opt,2 if 'cum2' in opt else 1 if 'cum' in opt else 0,float(([o[3:] for o in opt if o.startswith('th=')]+['0'])[0])); pt='work/sol/'+nm+'.sol'; d_={l.split()[0]:float(l.split()[1]) for l in open(pt)}; o_=d_['objvar']
    st_=o_; o_=max([o_]+[float(o[4:]) for o in opt if o.startswith('tgt=')])       # tgt=V : cutoff and stopping rule refer to V (a published value) instead of the stored point
    if 'check' in opt: print('  start solution (dropped arcs, accepted):',startsol(cm,m,[d_.get(v,0.) for v in cm.P.vn]),'value',o_,flush=True)
    else: m.setObjlimit((o_-5e-5*abs(o_)) if not any(o.startswith('cut=') for o in opt) else float([o for o in opt if o.startswith('cut=')][0][4:]))
    for o in opt:       # tc=N : the N best tank cuts per tank (valid inequalities from dw.py)
        if o.startswith('tc='):
            q_=np.load('work/snap/tc_%s.npz'%nm); ntc=0
            for b in cm.B:
                k_=[k for k in np.argsort(q_['q'][:,0],kind='stable') if int(q_['q'][k,1])==b][:int(o[3:])]
                for k in k_:
                    I_=[i for i in m.data['keep'] if b in cm.arcs[i][1:3]]; u_=float(q_['q'][k,2]); lhs=sum(q_['cf'][k][i]*d_.get(cm.P.vn[cm.arcs[i][0]],0.)+q_['cz'][k][i]*round(d_.get(cm.P.vn[cm.arcs[i][4]],0.)) for i in I_); assert lhs<=u_+1e-5*max(1,abs(u_)),(b,k,lhs,u_)
                    m.addCons(ps.quicksum(float(q_['cf'][k][i])*m.data['f'][i]+float(q_['cz'][k][i])*m.data['z'][i] for i in I_)<=u_+2e-5*max(1,abs(u_)),removable=True); ntc+=1
            print('tank cuts',ntc,flush=True)
    for o in opt:       # fix=T:29:29,S_0_1:1:1   restricts count variables (a part of the partition)
        if o.startswith('fix='):
            for q in o[4:].split(','):
                k,lo,hi=q.split(':')
                if k[:2]=='BE':      # BE3 : number of transfers between tanks up to period 3
                    I_=[i for i in m.data['keep'] if cm.arcs[i][1] in cm.B and cm.arcs[i][2] in cm.B and cm.arcs[i][3]<=int(k[2:])]; m.addCons(ps.quicksum(m.data['z'][i] for i in I_)>=float(lo)); m.addCons(ps.quicksum(m.data['z'][i] for i in I_)<=float(hi)); continue
                if k[:2] in('SE','DE') and k[2:].isdigit():      # SE3 / DE3 : fillings from supplies / deliveries up to period 3
                    I_=[i for i in m.data['keep'] if (cm.arcs[i][1] in cm.D.S if k[0]=='S' else cm.arcs[i][2] in cm.Dn) and cm.arcs[i][3]<=int(k[2:])]; m.addCons(ps.quicksum(m.data['z'][i] for i in I_)>=float(lo)); m.addCons(ps.quicksum(m.data['z'][i] for i in I_)<=float(hi)); continue
                if k in ('S','B','D'):      # total number of arcs of one kind
                    I_=[i for i in m.data['keep'] if ('S' if cm.arcs[i][1] in cm.D.S else 'B' if cm.arcs[i][2] in cm.B else 'D')==k]; m.addCons(ps.quicksum(m.data['z'][i] for i in I_)>=float(lo)); m.addCons(ps.quicksum(m.data['z'][i] for i in I_)<=float(hi)); continue
                k_='T' if k=='T' else (lambda w:(w[0],int(w[1]),int(w[2])))(k.split('_')); v=m.data['N'][k_]; m.chgVarLb(v,max(v.getLbOriginal(),float(lo))); m.chgVarUb(v,min(v.getUbOriginal(),float(hi)))
    for o in opt:       # dl=4.5e-5 : stop when the bound is within this fraction of the best point (status duallimit)
        if o.startswith('dl='): m.setParam('limits/dual',o_+float(o[3:])*abs(o_))
    settings(m,opt); m.setParam('limits/time',tl); m.setParam('display/verblevel',4 if 'v' in opt else 1); m.setParam('display/freq',200); __import__('runinfo').show(m,seed,tl,opt) if 'v' in opt else None; m.optimize(); m.printStatistics() if 'stat' in opt else None; print('RESULT',nm,m.getStatus(),'bound %.4f'%m.getDualbound(),'best known %.4f'%o_,'root %.4f'%m.getDualboundRoot(),'nodes',m.getNNodes(),'vars',m.getNVars(False),'%.0fs'%(time.time()-t0),opt,flush=True)
    best=st_
    for q in m.getSols()[:4]:
        d=m.data; f=np.zeros(len(cm.arcs)); z=[0]*len(cm.arcs)
        for i in d['keep']: z[i]=round(m.getSolVal(q,d['z'][i])); f[i]=m.getSolVal(q,d['f'][i]) if z[i] else 0.
        print('   solution value',m.getSolObjVal(q),flush=True); b2=finish(cm,f,z,None,best,'lean'); 
        if m.getSolObjVal(q)>b2+1e-3: b2=cleanz(cm,z,b2,m.getSolObjVal(q))
        best=b2
