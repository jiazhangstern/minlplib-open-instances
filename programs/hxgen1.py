# demonstration: heatexch_gen1 as written has a pole in its log-mean formula, exchanger areas can vanish
from nl import *; import numpy as np, highspy, math
P=read('heatexch_gen1'); n=P.n; H=highspy.Highs(); H.setOptionValue('output_flag',False); g=np.zeros(n)
for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)): g[j]=c
inf=highspy.kHighsInf
for j in range(n): H.addVar(max(P.lb[j],-inf),min(P.ub[j],inf)); H.changeColCost(j,0 if 84<=j<100 else g[j])
for j in P.int: H.changeColIntegrality(j,highspy.HighsVarType.kInteger)
for k in range(P.m):
    if P.con[k] and P.con[k][0]!='n': continue
    r={j:c for j,c in P.J[k].items() if c}; H.addRow(max(P.cl[k],-inf),min(P.cu[k],inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values())))
H.run(); x=np.array(H.getSolution().col_value); print('MILP without area',H.getInfo().objective_function_value)
for j in P.int: x[j]=round(x[j])
# stage splits: isothermal mixing
def split(F,Tin,Tout,qs,fl,to):
    tot=sum(x[q] for q in qs)
    for q,f,t in zip(qs,fl,to): x[f]=F*x[q]/tot if tot>1e-9 else F/len(qs); x[t]=x[Tout]
split(10,0,1,(8,10),(36,38),(52,54)); split(10,1,80,(9,11),(37,39),(53,55)); split(20,2,3,(12,14),(40,42),(56,58)); split(20,3,81,(13,15),(41,43),(57,59))
split(15,4,82,(8,12),(44,48),(60,64)); split(15,5,4,(9,13),(45,49),(61,65)); split(13,6,83,(10,14),(46,50),(62,66)); split(13,7,6,(11,15),(47,51),(63,67))
for a in (20,23,26,29): x[a+2]=10.; x[a+1]=10.+1e-6+1e-9; x[a]=x[a+1]+1e-6+1e-9
from nl import activity
for k in list(range(24,32))+list(range(40,44))+list(range(32,40))+list(range(44,48)):
    v=[j for j,c in P.J[k].items() if c][0]; x[v]=0.; x[v]=-activity(P,k,x)
print('objective',objective(P,x),'violation',violation(P,x),'areas',x[84:100].round(4),'units',[j for j in P.int if x[j]>.5],'min LMTD var',x[68:80].min())
