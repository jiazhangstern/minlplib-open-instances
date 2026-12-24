import sys; sys.path[:0]=['work','.']
from topo import *
P,el,A,f,vol,off,sv=load(); bs=[l.strip() for l in open(sys.argv[1]) if set(l.strip())<=set('01') and len(l.strip())==100][-1]; b=np.array([int(c) for c in bs]); n=100
Ks=np.array([A[:,off[i]:off[i+1]]@A[:,off[i]:off[i+1]].T for i in range(n)]); K=np.tensordot(b.astype(float),Ks,1); act=np.where(abs(K).sum(0)>1e-12)[0]; assert not f[np.setdiff1d(np.arange(len(f)),act)].any(); w=np.linalg.eigvalsh(K[np.ix_(act,act)]); print('ones',b.sum(),'smallest stiffness eigenvalue on active dofs',w[0])
u=np.zeros(len(f)); u[act]=np.linalg.solve(K[np.ix_(act,act)],f[act]); 
for _ in range(3): r=f-K@u; u[act]+=np.linalg.solve(K[np.ix_(act,act)],r[act])
x=[0.]*P.n; tot=0
for i,(t,q) in enumerate(el):
    sg=b[i]*(A[:,off[i]:off[i+1]].T@u); 
    for j,v in zip(q,sg): x[j]=float(v)
    x[P.int[i]]=float(b[i]); x[t]=float(math.fsum(v*v for v in sg)) if b[i] else 0.
o,v=objective(P,x),violation(P,x); print('objective',repr(o),'violation',v,'f.u',f@u)
if v<=1e-9:
    with open('work/sol/topopt-zhou-rozvany_75.sol','w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
