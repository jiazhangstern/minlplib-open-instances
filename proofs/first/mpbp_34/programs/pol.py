"""polish for a fixed design: LP with fixed split fractions (exactly consistent mixtures) alternating with LP at fixed compositions"""
from mps import *; import highspy
def simulate(cm,f,z):
    A={(b,-1):np.zeros(cm.nS) for b in cm.B}; xi={}
    for t in range(cm.T):
        for b in cm.B:
            r=A[b,t-1]; tot=r.sum(); O=[i for i in cm.outA.get((b,t),[]) if z[i]]; out=sum(f[i] for i in O)
            for i in O: xi[i]=f[i]/max(tot,1e-12)
            if O and abs(out-tot)<1e-4: 
                for i in O: xi[i]=f[i]/out
                rem=np.zeros(cm.nS)
            else: rem=r*max(0,1-out/tot) if O else r
            inn=np.zeros(cm.nS)
            for i in cm.inA.get((b,t),[]):
                if z[i]:
                    a=cm.arcs[i]
                    if a[1] in cm.B: q=A[a[1],t-1]; inn=inn+q/max(q.sum(),1e-12)*f[i]
                    else: inn[cm.S.index(a[1])]+=f[i]
            A[b,t]=rem+inn
    return A,xi
def lpstep(cm,z,A0,xi,mode,mg):
    """mode 'xi': out flow i = xi_i * content; mode 'p': out flow composition fixed at A0"""
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('primal_feasibility_tolerance',1e-10); H.setOptionValue('dual_feasibility_tolerance',1e-9); inf=highspy.kHighsInf; act=[i for i in range(len(cm.arcs)) if z[i]]; pos={}; nS=cm.nS; D=cm.D; P=cm.P; k=0; cost=[]
    lo=[];up=[]
    for i in act: pos['f',i]=k; k+=1; lo.append(cm.arcs[i][5]+mg); up.append(max(cm.arcs[i][6]-mg,cm.arcs[i][5]+mg)); cost.append(cm.c[i])
    inv={}
    for j,c in cm.other.items():
        if j in D.invvar: inv[D.invvar[j]]=c
    for b in cm.B:
        for t in range(cm.T):
            for s in range(nS): pos['A',b,t,s]=k; k+=1; lo.append(0.); up.append(inf); cost.append(inv.get((b,t),0.))
    for d in cm.Dn:
        for t in range(cm.T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]
            for i in cm.inA.get((d,t),[]):
                if z[i]: cost[pos['f',i]]+=P.g.get(j,0.)
    for i in range(k): H.addVar(lo[i],up[i]); H.changeColCost(i,float(cost[i]))
    H.changeObjectiveSense(highspy.ObjSense.kMaximize)
    def row(d,l,u): d={a:c for a,c in d.items() if c}; H.addRow(l,u,len(d),np.array(list(d),dtype=np.int32),np.array(list(d.values()),float))
    def gterm(i,s):
        a=cm.arcs[i]
        if a[1] in cm.B:
            if mode=='xi': return {pos['A',a[1],a[3]-1,s]:xi[i]}
            q=A0[a[1],a[3]-1]; return {pos['f',i]:q[s]/q.sum()}
        return {pos['f',i]:1.} if cm.S[s]==a[1] else {}
    for i in act:
        a=cm.arcs[i]
        if a[1] in cm.B:
            if mode=='xi': r={pos['A',a[1],a[3]-1,s]:-xi[i] for s in range(nS)}; r[pos['f',i]]=1.; row(r,0.,0.)
            if a[2] in cm.Dn:
                for q in cm.cuts[a[2]]: row({pos['A',a[1],a[3]-1,s]:q[s] for s in range(nS)},-inf,-mg*50)
    for sn in cm.S:
        for t in range(cm.T):
            L=[i for i in cm.outA.get((sn,t),[]) if z[i]]
            if L: row({pos['f',i]:1. for i in L},D.sup[sn,t],D.sup[sn,t])
    for b in cm.B:
        for t in range(cm.T):
            row({pos['A',b,t,s]:1. for s in range(nS)},-inf,cm.cap[b,t]-mg)
            O=[i for i in cm.outA.get((b,t),[]) if z[i]]
            if O and mode=='p': r={pos['A',b,t-1,s]:1. for s in range(nS)}; r.update({pos['f',i]:-1. for i in O}); row(r,0.,inf)
            for s in range(nS):
                r={pos['A',b,t,s]:1.}
                if t: r[pos['A',b,t-1,s]]=-1.
                for i in cm.inA.get((b,t),[]):
                    if z[i]:
                        for a,c in gterm(i,s).items(): r[a]=r.get(a,0)-c
                for i in O:
                    for a,c in gterm(i,s).items(): r[a]=r.get(a,0)+c
                row(r,0.,0.)
    for d in cm.Dn:
        for t in range(cm.T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=[i for i in cm.inA.get((d,t),[]) if z[i]]
            if L: row({pos['f',i]:1. for i in L},P.lb[j]+(mg if P.lb[j]>0 else 0),P.ub[j]-mg)
    H.run(); 
    if H.getModelStatus()!=highspy.HighsModelStatus.kOptimal: return None
    x=np.array(H.getSolution().col_value); f=np.zeros(len(cm.arcs))
    for i in act: f[i]=x[pos['f',i]]
    return f,H.getInfo().objective_function_value
def refine(cm,f,z,it=40,mg=0.):
    """returns (objective, violation, x) of the best clean point"""
    z=[1 if q>.5 else 0 for q in z]; f=np.where(np.array(z)>0,f,0.); best=None; last=None; bad=0; lam=1.
    for k in range(it):
        A,xi=simulate(cm,f,z); r=lpstep(cm,z,A,xi,'xi',mg); imp=False
        if r is not None:
            f1=r[0]; x=totarget(cm,f1,z); o,v=objective(cm.P,x),violation(cm.P,x)
            if v<=1e-8 and (best is None or o>best[0]+1e-6): best=(o,v,x); imp=True
            f=f1; last=f1
        bad=0 if imp else bad+1
        if bad>=4: break
        if not imp and last is not None: lam*=.4; f=last
        A,_=simulate(cm,f,z); r2=lpstep(cm,z,A,None,'p',mg)
        if r2 is None: break
        f=(1-lam)*f+lam*r2[0]
    return best
