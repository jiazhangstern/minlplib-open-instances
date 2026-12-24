"""faclay: permutation -> full model point"""
import sys; sys.path[:0]=['work','.']
from show import *; import numpy as np
N=int(sys.argv[1]); P=read('faclay%d'%N); print(P.n,P.m,len(P.int),P.sense); print(s(P.obj)[:300]); 
for k in range(3): print(s(P.con[k])[:200],{P.vn[j]:c for j,c in list(P.J[k].items())[:8]},P.cl[k],P.cu[k])
print(P.vn[:5],P.vn[-3:]); X=[solx(P,d) for d in readsol(P.name).values()]; print([(objective(P,x),violation(P,x)) for x in X])
