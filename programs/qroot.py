import sys; nm=sys.argv[1]
from qbb import *
for rl in (1,2,3):
    try:
        t=time.time(); q=Q(nm,9.9e-5,rl); allv=[j for j in range(q.n0) if any(j in m for m in q.pr)]; M=LP(q,q.lb,q.ub); v,x=M.solve(q.c); print(nm,'RLT',rl,'UB %.6f T %.6f'%(q.UB,q.T),'products',len(q.pr),'rows',q.m0,'added',q.nr,'cover',len(q.cov),'inf',int((~np.isfinite(q.lb+q.ub)).sum()),'root %.4f'%(v+q.c0),'%.2fs'%(time.time()-t),flush=True)
        if np.isfinite(q.lb+q.ub).all() and len(q.pr)<900: l,u,v,x,n=tight(q,q.lb,q.ub,allv,3); print('     after range tightening','closed' if l is None else '%.4f'%v,n,'LPs %.0fs'%(time.time()-t),flush=True)
    except Exception as e: print(nm,rl,'ERR',type(e).__name__,str(e)[:150])
