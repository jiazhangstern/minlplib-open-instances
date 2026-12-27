"""export10.py NAME OUT.mps : linear relaxation of the component model (gabm.build(..., relax=True)) with all variables continuous"""
import sys; sys.path[:0]=['.','../..']
from gabm import *
g=G(sys.argv[1]); m=build(g,1,True)
for v in m.getVars(): m.chgVarType(v,'C')
m.hideOutput(); m.writeProblem(sys.argv[2]); print('columns',m.getNVars(),'rows',m.getNConss())
