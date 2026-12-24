"""controls for a claimed mpbp optimum. python mpctl.py NAME OPT SEED"""
import sys; sys.path[:0]=['work','.']
from mps import *; import glob
nm,opt,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); cm=CM(nm); P=cm.P; d=1e-4*abs(opt)
def load(fn): return solx(P,{l.split()[0]:float(l.split()[1]) for l in open(fn) if len(l.split())>=2})
pts=[('listed/'+k,solx(P,v)) for k,v in readsol(nm).items()] if True else []
for fn in glob.glob('prior/points/%s*.sol'%nm)+['work/sol/%s.sol'%nm]: pts.append((fn,load(fn)))
for t,x in pts:
    m=build(cm,0); m.hideOutput(); 
    try: ok=warm(cm,m,x)
    except AssertionError as e: ok='assert'
    print('  point',t[-40:],round(objective(P,x),4),'viol %.1e'%violation(P,x),'accepted by the reformulation:',ok,flush=True)
for tag,rhs in (('beyond optimum (must be infeasible)',opt+d),('below optimum (must be feasible)',opt-d)):
    m=build(cm,seed); m.hideOutput(); e=m.getObjective(); m.addCons(quicksum(c*t[0] for t,c in e.terms.items() if len(t.vartuple)==1)>=rhs) if hasattr(e,'terms') else None
    m.setParam('limits/time',float(sys.argv[4]) if len(sys.argv)>4 else 240.); m.optimize(); print(nm,tag,rhs,m.getStatus(),'solutions',m.getNSols(),'nodes',m.getNNodes(),'%.0fs'%m.getSolvingTime(),flush=True)
