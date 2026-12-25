import sys; sys.path[:0]=['work','.']
from show import *; import numpy as np, math
P=read('elec200'); X=np.array([[float(t) for t in l.split()] for l in open('work/el_1.txt').read().split('\n')[1:201]]); X/=np.linalg.norm(X,axis=1)[:,None]
x=X.T.ravel().tolist(); print('order check: rows use x_i,x_{i+200},x_{i+400}'); o,v=objective(P,x),violation(P,x); print('objective',o,'violation',v)
with open('work/sol/elec200.sol','w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n)))
