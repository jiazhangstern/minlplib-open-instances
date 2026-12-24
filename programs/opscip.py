"""opscip.py name seconds seed [emph] : SCIP on the .nl model, logs bound/point, saves best solution as runs/op/NAME_seed.sol"""
import sys,os; from pyscipopt import Model,SCIP_PARAMEMPHASIS as E
nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); em=sys.argv[4] if len(sys.argv)>4 else ''
m=Model(); m.readProblem('data/minlplib/x_nl/minlplib/nl/%s.nl'%nm); m.setParam('limits/time',tl); m.setParam('randomization/randomseedshift',seed); m.setParam('display/freq',5000); m.setParam('limits/memory',4000); m.setParam('limits/gap',1e-6); m.setParam('timing/clocktype',1)
if em=='opt': m.setEmphasis(E.OPTIMALITY,quiet=True)
if em=='feas': m.setEmphasis(E.FEASIBILITY,quiet=True)
s='data/minlplib/x_sol/minlplib/sol/%s.p1.sol'%nm
m.optimize(); print('RESULT',nm,seed,em,m.getStatus(),'sense',m.getObjectiveSense(),'dual %.10g'%m.getDualbound(),'primal %.10g'%m.getPrimalbound(),'gap %.2e'%m.getGap(),'nodes',m.getNNodes(),'time %.0f'%m.getSolvingTime(),flush=True)
if m.getNSols(): m.writeBestSol('runs/op/%s_%d%s.sol'%(nm,seed,em))
