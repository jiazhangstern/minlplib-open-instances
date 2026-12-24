import sys; from pyscipopt import Model
for f in sys.argv[1:]:
    m=Model(); m.hideOutput(); m.readProblem(f); m.setParam('limits/gap',0.); m.setParam('numerics/feastol',1e-9); m.setParam('limits/time',50); m.optimize(); print(f,m.getStatus(),'SCIP bound %.9g'%m.getDualbound(),'value %.9g'%m.getPrimalbound())
