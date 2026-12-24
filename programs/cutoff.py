"""SCIP with an objective cutoff: proves no feasible point better than CUT (infeasible/optimal at cutoff), or reports the bound.  usage: cutoff.py name CUT seconds seed"""
import sys,os; from pyscipopt import Model
nm,cut,tl,seed=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); f=[p for p in ('data/minlplib/nl/%s.nl'%nm,'data/minlplib/x_nl/minlplib/nl/%s.nl'%nm) if os.path.exists(p)][0]
m=Model(); m.readProblem(f); m.setObjlimit(cut); m.setParam('limits/time',tl); m.setParam('randomization/randomseedshift',seed); m.setParam('numerics/feastol',1e-8); m.setParam('display/freq',2000); m.optimize(); print('RESULT',nm,m.getStatus(),'bound',repr(m.getDualbound()),'cutoff',cut,'nodes',m.getNNodes(),'solutions',m.getNSols(),flush=True)
