"""mpbp batch-commodity strengthening on top of mps.build.  python mpb.py NAME SECONDS SEED [relax] [nob] [nod] [nowarm]"""
from mps import *
def strengthen(cm,m,dem=True):
    d=m.data; D=cm.D; T=cm.T; P=cm.P; n=len(cm.arcs); f,z,g,y,I,A=d['f'],d['z'],d['g'],d['y'],d['I'],d['A']
    K=[(s,t) for s in range(cm.nS) for t in range(T) if D.sup[cm.S[s],t]>0]; sup={k:D.sup[cm.S[k[0]],k[1]] for k in K}
    h={}; H={}
    for k in K:
        for b in cm.B:
            for t in range(k[1],T): H[b,t,k]=m.addVar(lb=0,ub=min(sup[k],cm.cap[b,t]),name='H%d_%d_%d_%d'%(b,t,k[0],k[1]))
    byd={d_:[] for d_ in cm.Dn}
    for i,a in enumerate(cm.arcs):
        t=a[3]
        if a[1] in cm.B:
            if t==0: continue
            for k in K:
                if k[1]<t:
                    u=min(sup[k],a[6]); h[i,k]=m.addVar(lb=0,ub=u,name='h%d_%d_%d'%(i,k[0],k[1])); m.addCons(h[i,k]<=u*z[i])
            for s in range(cm.nS): m.addCons(quicksum(h[i,k] for k in K if k[0]==s and k[1]<t)==g[i][s])
        else:
            k=(cm.S.index(a[1]),t)
            if k in sup: h[i,k]=f[i]
    for k in K:
        for b in cm.B:
            for t in range(k[1],T):
                In=[h[i,k] for i in cm.inA.get((b,t),[]) if (i,k) in h]; Out=[h[i,k] for i in cm.outA.get((b,t),[]) if (i,k) in h]; prev=H.get((b,t-1,k),0)
                m.addCons(H[b,t,k]==prev+quicksum(In)-quicksum(Out)); 
                u=min(sup[k],cm.cap[b,t])
                if Out: m.addCons(quicksum(Out)<=u*(1-y[b,t])); m.addCons(quicksum(Out)<=prev)
                if In: m.addCons(quicksum(In)<=min(sup[k],cm.cap[b,t])*y[b,t])
    for b in cm.B:
        for t in range(T):
            for s in range(cm.nS): m.addCons(quicksum(H[b,t,k] for k in K if k[0]==s and k[1]<=t)==A[b,s,t])
    # minimum deliveries as commodities e=(d,t): amount lb carried on arcs, bounded by lb*z
    if dem:
        E=[]
        for d_ in cm.Dn:
            for t in range(T):
                j=[j for j in D.ext.get((d_,t),[]) if P.ub[j]>0][0]
                if P.lb[j]>0: E.append((d_,t,P.lb[j]))
        w={}; tot={i:[] for i in range(n)}
        for e,(d_,te,lb) in enumerate(E):
            G={}
            for i,a in enumerate(cm.arcs):
                t=a[3]
                if a[2]==d_ and t==te or (a[2] in cm.B and t<te):
                    if a[1] in cm.B and t==0: continue
                    if a[6]<=0: continue
                    u=min(lb,a[6]); v=m.addVar(lb=0,ub=u,name='w%d_%d'%(i,e)); w[i,e]=v; m.addCons(v<=u*z[i]); tot[i].append(v)
            for b in cm.B:
                pv=None
                for t in range(te+1):
                    In=[w[i,e] for i in cm.inA.get((b,t),[]) if (i,e) in w]; Out=[w[i,e] for i in cm.outA.get((b,t),[]) if (i,e) in w]
                    if t==te: 
                        if pv is not None: m.addCons(quicksum(Out)==pv)
                        break
                    v=m.addVar(lb=0,ub=min(lb,cm.cap[b,t]),name='W%d_%d_%d'%(b,t,e)); G[b,t]=v; m.addCons(v==(pv if pv is not None else 0)+quicksum(In)-quicksum(Out)); 
                    if Out and pv is not None: m.addCons(quicksum(Out)<=pv); m.addCons(quicksum(Out)<=lb*(1-y[b,t]))
                    if In: m.addCons(quicksum(In)<=lb*y[b,t])
                    pv=v
            m.addCons(quicksum(w[i,e] for i in cm.inA.get((d_,te),[]) if (i,e) in w)==lb)
        for i in range(n):
            if tot[i]: m.addCons(quicksum(tot[i])<=f[i])
    d['h']=h; d['H']=H; return m
def layers(cm):
    """layer index of every tank (longest path from the supplies)"""
    pre={b:{a[1] for a in cm.arcs if a[2]==b and a[1] in cm.B} for b in cm.B}; L={}
    def go(b):
        if b not in L: L[b]=0 if not pre[b] else 1+max(go(p) for p in pre[b])
        return L[b]
    [go(b) for b in cm.B]; return L
def aggregate(cm,m,prio=10000,batch=False):
    """integer counts of open arcs per class and period, with layer balances.  classes: supply s, layer->layer, layer->customer d"""
    d=m.data; T=cm.T; D=cm.D; L=layers(cm); nl=max(L.values())+1; f,z,I,y=d['f'],d['z'],d['I'],d['y']; C={}
    for i,a in enumerate(cm.arcs):
        key=('S',a[1],0) if a[1] in D.S else ('B',L[a[1]],L[a[2]]) if a[2] in cm.B else ('D',L[a[1]],a[2]); C.setdefault(key+(a[3],),[]).append(i)
    N={}; F={}
    for k,l in C.items():
        U=max(cm.arcs[i][6] for i in l); 
        if U<=0: continue
        lay_cap=sum(cm.cap[b,0] for b in cm.B if (L[b]==k[1] if k[0]!='S' else L[b]==0)); tot=min(sum(cm.arcs[i][6] for i in l),lay_cap,sum(D.sup[s,t] for s in cm.S for t in range(k[3]+(k[0]=='S'))) if k[0]!='S' else D.sup[k[1],k[3]])
        N[k]=m.addVar(vtype='I',lb=0,ub=len(l),name='N_%s_%d_%d_%d'%k); F[k]=m.addVar(lb=0,ub=tot,name='F_%s_%d_%d_%d'%k); m.addCons(N[k]==quicksum(z[i] for i in l)); m.addCons(F[k]==quicksum(f[i] for i in l)); m.addCons(F[k]<=U*N[k]); m.chgVarBranchPriority(N[k],prio)
    V={(l,t):m.addVar(lb=0,ub=sum(cm.cap[b,t] for b in cm.B if L[b]==l),name='V%d_%d'%(l,t)) for l in range(nl) for t in range(T)}
    for l in range(nl):
        for t in range(T):
            m.addCons(V[l,t]==quicksum(I[b,t] for b in cm.B if L[b]==l)); In=[F[k] for k in F if k[3]==t and (k[0]=='S' and l==0 or k[0]=='B' and k[2]==l)]; Out=[F[k] for k in F if k[3]==t and k[0] in 'BD' and k[1]==l]
            m.addCons(V[l,t]==(V[l,t-1] if t else 0)+quicksum(In)-quicksum(Out))
            if t: m.addCons(quicksum(Out)<=V[l,t-1])
    NT=m.addVar(vtype='I',lb=0,ub=len(z),name='NTOT'); m.addCons(NT==quicksum(N.values())); m.chgVarBranchPriority(NT,prio+1); FT=m.addVar(vtype='I',lb=0,ub=len(cm.B)*T,name='FTOT'); m.addCons(FT==quicksum(y.values()))
    d['N']=N; d['F']=F; d['V']=V; return len(N)
def latest(cm):
    """last period at which material entering a tank can still reach a customer"""
    T=cm.T; L={}
    def go(b):
        if b in L: return L[b]
        v=-1
        for a in cm.arcs:
            if a[1]==b:
                if a[2] in cm.Dn: v=max(v,T-2)
                elif a[2] in cm.B: v=max(v,go(a[2])-1)
        L[b]=v; return v
    for b in cm.B: go(b)
    return L
def trim(cm,m):
    """fix tank-to-tank arcs whose material can no longer be delivered.  Dominance: keep the material where it is.
    needs: transfer costs <=0, no inventory cost, and nothing enters the sending tank afterwards (checked)"""
    L=latest(cm); D=cm.D; k=0; ts=max(t for s in cm.S for t in range(cm.T) if D.sup[s,t]>0); fed={a[2] for a in cm.arcs if a[1] in cm.S}; assert not any(j in D.invvar for j in cm.other)
    for i,a in enumerate(cm.arcs):
        if a[1] in cm.B and a[2] in cm.B and a[3]>L[a[2]]:
            assert cm.c[i]<=0 and cm.cb[i]<=0 and a[5]>=0
            # later inflow of the sending tank: only from arcs that are themselves useless (t>L) or from supplies (none after ts)
            assert a[1] not in fed or a[3]>=ts
            assert a[3]>=L[a[1]]
            m.chgVarUb(m.data['z'][i],0); m.chgVarUb(m.data['f'][i],0); k+=1
    return k
if __name__=='__main__':
    nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); opt=sys.argv[4:]; t0=time.time(); cm=CM(nm)
    m=build(cm,seed,relax='relax' in opt)
    if 'nob' not in opt: strengthen(cm,m,'nod' not in opt)
    if 'agg' in opt: print('  count variables',aggregate(cm,m),flush=True)
    if 'agg0' in opt: print('  count variables',aggregate(cm,m,0),flush=True)
    if 'trim' in opt: print('  trimmed arcs',trim(cm,m),flush=True)
    if 'noh' in opt: m.setHeuristics(__import__('pyscipopt').SCIP_PARAMSETTING.OFF)
    if 'sepf' in opt: m.setSeparating(__import__('pyscipopt').SCIP_PARAMSETTING.FAST)
    m.setParam('limits/time',tl); m.setParam('display/verblevel',4 if 'v' in opt else 1); m.setParam('display/freq',500)
    if 'yp' in opt:
        for v in m.data['y'].values(): m.chgVarBranchPriority(v,1000)
        for v in m.data['z']: m.chgVarBranchPriority(v,100)
    if 'zp' in opt:
        for v in m.data['z']: m.chgVarBranchPriority(v,100)
        for v in m.data['y'].values(): m.chgVarBranchPriority(v,100)
    pt='work/sol/'+nm+'.sol'
    if os.path.exists(pt) and 'relax' not in opt:       # only the value is used, as a cutoff
        o_=float(open(pt).readline().split()[1]); m.setObjlimit(o_-1e-4*abs(o_)*.5)
    for o in opt:
        if o.startswith('nodes='): m.setParam('limits/nodes',int(o[6:]))
    m.optimize(); print('RESULT',nm,m.getStatus(),'bound %.4f'%m.getDualbound(),'primal %.4f'%m.getPrimalbound(),'firstLP %.3f'%m.getFirstLpDualboundRoot() if hasattr(m,'getFirstLpDualboundRoot') else 'root %.4f'%m.getDualboundRoot(),'nodes',m.getNNodes(),'vars',m.getNVars(False),'%.0fs'%(time.time()-t0),opt,flush=True)
