import sys; sys.path[:0]=['work','.']
import io,contextlib,os
with contextlib.redirect_stdout(io.StringIO()):
    from sp import *
a=np.load(sys.argv[1]).astype(float); KM=Q@(a[:,None]*W); u=np.linalg.solve(KM,F)
for _ in range(3): u+=np.linalg.solve(KM,F-KM@u)
x=[0.]*P.n
for i,j in enumerate(B): x[j]=float(a[i])
for j,(e,c) in ar.items(): x[j]=c*a[e]
for i,j in enumerate(us): x[j]=float(u[i])
for f,(v,d) in fo.items(): x[f]=x[v]*math.fsum(c*x[j] for j,c in d.items())
o,v=objective(P,x),violation(P,x); print('space960',o,'violation',v,'max displacement',abs(u).max())
if v<1e-9:
    fn='work/sol/space960.sol'; prev=float(open(fn).readline().split()[1]) if os.path.exists(fn) else 1e99
    if o<prev:
        with open(fn,'w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
