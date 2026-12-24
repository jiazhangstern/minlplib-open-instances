import sys; sys.path[:0]=['prior/scripts','work','.']
from srflp import *; import numpy as np; from show import *
n=int(sys.argv[1]); nm='faclay%d'%n; p=[int(a) for a in np.load(sys.argv[2])]; P,n_,l,c,D,K0,model,z=load(nm); best=None
for o in (p,p[::-1]):
    val,xd=model(o); x=[0.]*P.n
    for a,b in xd.items(): x[a]=float(b)
    x[z]=float(val); r=(objective(P,x),violation(P,x),x)
    if best is None or r[0]<best[0]: best=r
print(nm,'exact',val,'objective',best[0],'violation',best[1])
assert best[1]<=1e-9
with open('work/sol/%s.sol'%nm,'w') as h: h.write('objvar %.15g\n'%best[0]+''.join('%s %.17g\n'%(P.vn[j],best[2][j]) for j in range(P.n) if best[2][j] and P.vn[j]!='objvar'))
