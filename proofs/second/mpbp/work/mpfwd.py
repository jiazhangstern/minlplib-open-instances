"""check that the reformulation loses no feasible point: points of the ORIGINAL model found by SCIP under random objectives must be feasible in the reformulation with the same objective value.
python mpfwd.py NAME SECONDS SEED"""
import sys,time; sys.path[:0]=['work','.']
from mps import *
nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); cm=CM(nm); P=cm.P; f='data/minlplib/x_nl/minlplib/nl/%s.nl'%nm; rng=np.random.default_rng(seed); t0=time.time(); m2=build(cm,0); m2.hideOutput(); n=len(cm.arcs); tot=ok=bad=0; seen=set(); vals=[]
class Cap: pass
def check(x):
    fl=np.array([x[a[0]] for a in cm.arcs]); tiny=fl[(fl>0)&(fl<1e-6)]; fl=np.where(fl<1e-6,0.,fl); z=[round(x[a[4]]) for a in cm.arcs]; _,A,g=cm.recover(fl,z); d=m2.data; s=m2.createSol(); S=lambda v,a:m2.setSolVal(s,v,float(a))
    for i in range(n):
        S(d['f'][i],fl[i]); S(d['z'][i],z[i])
        if d['g'][i] is not None: [S(d['g'][i][k],g[i,k]) for k in range(cm.nS)]
    for b in cm.B:
        pr=np.r_[1.,np.zeros(cm.nS-1)]
        for t in range(cm.T):
            I=A[b,t].sum(); S(d['I'][b,t],I); S(d['y'][b,t],1. if any(z[i] for i in cm.inA.get((b,t),[])) else 0.)
            if I>1e-9: pr=A[b,t]/I
            for k in range(cm.nS): S(d['A'][b,k,t],A[b,t][k]); S(d['p'][b,k,t],pr[k])
    a=m2.checkSol(s,printreason=False,original=True)
    if not a: print('   zeroed tiny flows',tiny[:4]); m2.hideOutput(False); m2.checkSol(s,printreason=True,original=True); m2.hideOutput()
    return a,m2.getSolObjVal(s)
base=[solx(P,d) for d in readsol(nm).values()]
import os
for fn in ('prior/points/%s.sol'%nm,'work/sol/%s.sol'%nm):
    if os.path.exists(fn): base.append(solx(P,{l.split()[0]:float(l.split()[1]) for l in open(fn) if len(l.split())>=2}))
k=0
while time.time()-t0<tl:
    k+=1; m=Model(); m.hideOutput(); m.readProblem(f); V={v.name:v for v in m.getVars()}; am=max(cm.arcs,key=lambda a:a[6])[6]
    m.setObjective(quicksum(float(rng.normal(-.3,1))*V[P.vn[a[0]]]+float(rng.normal(0,.3)*am)*V[P.vn[a[4]]] for a in cm.arcs),'minimize'); b0=base[int(rng.integers(len(base)))]; keep=rng.uniform(.6,.97)
    for j in P.int:
        if rng.random()<keep: r=round(b0[j]); v=V[P.vn[j]]; m.chgVarLb(v,r); m.chgVarUb(v,r)
    m.setParam('limits/solutions',int(rng.integers(1,8))); m.setParam('limits/time',4.); m.setParam('numerics/feastol',1e-8); m.setParam('randomization/randomseedshift',int(rng.integers(1e6))); m.optimize()
    for s in m.getSols():
        x=[m.getSolVal(s,V[P.vn[j]]) for j in range(P.n)]
        for j in P.int: x[j]=float(round(x[j]))
        v=violation(P,x)
        if v>1e-7: continue
        o=objective(P,x); key=round(o,6)
        if key in seen: continue
        seen.add(key); base.append(x); a,o2=check(x); tot+=1; ok+=bool(a); vals.append(o)
        if not a or abs(o-o2)>1e-5*max(1,abs(o)): bad+=1; print('  PROBLEM',nm,'orig value',o,'viol %.1e'%v,'in reformulation',a,o2,flush=True)
print(nm,'random objectives',k,'original points tested',tot,'accepted',ok,'problems',bad,'values',(round(min(vals),3),round(max(vals),3)) if vals else None,'%.0fs'%(time.time()-t0))
