"""exact convex MINLP for waternd_* solved by SCIP with lazily added tangents (python constraint handler). args: net seconds seed UB"""
from wnlb import *; from pyscipopt import Model as SM, Conshdlr, SCIP_RESULT, quicksum
net,TL,seed,UB=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); ALL=[]


# rebuild list of all rows (constructor flushed them already)
class M2(Model):
    def flush(s): s.all=getattr(s,'all',[])+list(s.R); Model.flush(s)
TG=__import__('pickle').load(open(sys.argv[5],'rb')) if len(sys.argv)>5 else None; m=M2(net,1,TG); m.H.setOptionValue("solver","ipm"); t0=time.time()
for it in range(40):
    st,v,x=m.solve(); m.H.setOptionValue("solver","simplex"); n=m.sep(x)
    if not n: break
    m.flush()
print('root LP %.4f rows %d %.0fs'%(v,len(m.all),time.time()-t0),flush=True)
rc=np.array(m.H.getSolution().col_dual); drop={z for z in m.z.values() if x[z]<1e-9 and rc[z]>UB-v+1e-4}; print('class variables',len(m.z),'removed by reduced cost',len(drop),flush=True)
S=SM(); S.hideOutput(False); S.setParam('limits/time',TL); S.setParam('randomization/randomseedshift',seed); S.setParam('display/freq',500); S.setParam('limits/memory',5000); S.setObjlimit(UB+1e-4); S.setParam('timing/clocktype',2)
Zs=set(m.z.values()); dead=set()
for r,z,q,y,E1,E2,qm,ym in m.it:
    if z in drop: dead|={z,q,y,E1,E2}
X=[None]*len(m.V)
for j,(l,u,c) in enumerate(m.V):
    if j in dead: continue
    X[j]=S.addVar('v%d'%j,'B' if j in Zs else 'C',lb=None if l==-inf else l,ub=None if u==inf else u,obj=c)
for l,u,J in m.all:
    J={j:c for j,c in J.items() if j not in dead}
    if not J: continue
    e=quicksum(c*X[j] for j,c in J.items())
    if l==u: S.addCons(e==l)
    else:
        if l>-inf: S.addCons(e>=l)
        if u<inf: S.addCons(e<=u)
for e in range(m.M):
    ks=[(d,k) for d in (0,1) for k in range(m.C) if (e,d,k) in m.z and m.z[e,d,k] not in drop]; ds={d for d,k in ks}
    if len(ds)==2: D_=S.addVar('dir%d'%e,'B'); S.addCons(D_==quicksum(X[m.z[e,d,k]] for d,k in ks if d==0)); S.chgVarBranchPriority(D_,10)
    kk=sorted({k for d,k in ks})
    for c in kk[:-1]: u=S.addVar('u%d_%d'%(e,c),'B'); S.addCons(u==quicksum(X[m.z[e,d,k]] for d,k in ks if k<=c)); S.chgVarBranchPriority(u,5)
IT=[t for t in m.it if t[1] not in drop]
class H(Conshdlr):
    def cuts(s,sol,add,tol=1e-6):
        n=0
        for r,z,q,y,E1,E2,qm,ym in IT:
            zz=S.getSolVal(sol,X[z])
            if zz<1e-6: continue
            qv,yv,ev=S.getSolVal(sol,X[q]),S.getSolVal(sol,X[y]),S.getSolVal(sol,X[E1])+S.getSolVal(sol,X[E2]); q0=min(max(qv/zz,0),qm); y0=min(max(yv/zz,0),ym*1.0000001); f=(r*q0**p/p+r**(-1/EXP)*y0**pc/pc)*zz
            if f-ev>tol or r*q0**EXP*zz-yv>tol:
                n+=1
                if add: k0=len(m.R); m.cut(r,z,q,y,E1,E2,q0,y0); R=m.R[k0:]; m.R=[]; [S.addCons(quicksum(c*X[j] for j,c in J.items())>=0,separate=True,initial=True,removable=True,propagate=False) for l,u,J in R if max(-sum(c*S.getSolVal(sol,X[j]) for j,c in J.items()),0)>1e-9]
        return n
    def conscheck(s,constraints,solution,*a): return {'result':SCIP_RESULT.INFEASIBLE if s.cuts(solution,False) else SCIP_RESULT.FEASIBLE}
    def consenfolp(s,constraints,n,sol): return {'result':SCIP_RESULT.CONSADDED if s.cuts(None,True) else SCIP_RESULT.FEASIBLE}
    def consenfops(s,constraints,n,*a): return {'result':SCIP_RESULT.INFEASIBLE if s.cuts(None,False) else SCIP_RESULT.FEASIBLE}
    def conslock(s,c,l,p_,n_): 
        for t in IT:
            for j in t[1:6]: S.addVarLocks(X[j],p_+n_,p_+n_)
h=H(); S.includeConshdlr(h,'loss','',sepapriority=0,enfopriority=-10,chckpriority=-10,sepafreq=-1,propfreq=-1,eagerfreq=-1,maxprerounds=0,delaysepa=False,delayprop=False,needscons=False)
S.optimize(); print('RESULT',net,S.getStatus(),'bound %.4f'%S.getDualbound(),'best',S.getPrimalbound() if S.getNSols() else None,'nodes',S.getNNodes(),'%.0fs'%(time.time()-t0))
if S.getNSols():
    b=S.getBestSol(); c=[max(range(m.C),key=lambda k:sum(S.getSolVal(b,X[m.z[e,d,k]]) for d in (0,1) if (e,d,k) in m.z and m.z[e,d,k] not in drop)) for e in range(m.M)]; open(net+'.mip%d'%seed,'w').write(' '.join(map(str,c))); print('design cost',sum(m.P[e][5][k] for e,k in enumerate(c)))
