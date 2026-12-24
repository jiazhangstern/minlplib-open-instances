import sys, json, time
from pyscipopt import Model
from common import NL, ROOT
name, tl = sys.argv[1], float(sys.argv[2]); tag = sys.argv[3] if len(sys.argv)>3 else 'base'
m = Model(); m.hideOutput(); t=time.time(); r=dict(name=name,tl=tl,tag=tag)
try:
    m.readProblem(NL+name+'.nl')
    m.setParam('limits/time',tl); m.setParam('limits/memory',3000); m.setParam('limits/gap',1e-6)
    m.optimize()
    r.update(status=m.getStatus(),sense=m.getObjectiveSense(),dual=m.getDualbound(),primal=m.getPrimalbound(),nodes=m.getNTotalNodes(),nsol=m.getNSols())
    if m.getNSols(): m.writeBestSol(f'{ROOT}/runs/scip/{name}.{tag}.sol')
except Exception as e: r['error']=repr(e)[:200]
r['time']=round(time.time()-t,1)
open(f'{ROOT}/runs/scip/{name}.{tag}.json','w').write(json.dumps(r))
