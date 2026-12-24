"""certificate and independent check for chimera_selby-c16-01.  strip minima are recomputed with the first session's numpy routine (different elimination order, no shared code)"""
import sys,numpy as np,itertools; sys.path[:0]=['work','prior/scripts','.']
from stripdual import Dual,SC; from c16_verify import strip_min; from chem import *
P,Q,C,V,H,const=lattice(); z=np.load('work/c16_th_4_1.npz'); st=z['st'].tolist(); D=Dual(C,V,H,4,st,2); D.th=[[z['%d_%d'%(i,k)] for k in range(3)] for i in range(len(st))]; e,r,I=D.solve()
np.savez_compressed('results/chimera/chimera_selby-c16-01.split.npz',w=4,st=np.array(st),SC=SC,Q=np.array(Q),**{'%s%d'%('CVH'[k],i):t[k] for i,t in enumerate(I) for k in range(3)})
c=np.load('results/chimera/chimera_selby-c16-01.split.npz'); tot=[np.zeros_like(a) for a in (C,V,H)]; e2=0; per=[]
for i,p in enumerate(c['st']):
    t=[c['%s%d'%(k,i)] for k in 'CVH']; assert not t[2][:,3].any() and not t[1][15].any()
    for k in range(3):
        w=4 if k<2 else 3; tot[k][:,p:p+w]+=t[k][:,:w]
    m=strip_min(t[0],t[1],t[2],np.zeros((16,4,2,4),np.int64)); per.append(m); e2+=m
assert all((a==int(c['SC'])*b).all() for a,b in zip(tot,(C,V,H))); par=int(abs(C).sum()+abs(V).sum()+abs(H).sum())%2
print('split sums exactly; C solver',e,'numpy solver',e2,'strip minima equal',[x[0] for x in r]==per,'bound',e2/int(c['SC']),'parity of couplings',par); lb=-(-e2//int(c['SC'])); lb+=(lb-par)%2; print('integer bound with parity',lb,'objective <=',const-lb/20)
# brute force on random 2x2 and 3x1 lattices
from stripdual import L,ptr; import ctypes as ct
rng=np.random.default_rng(1); ok=0
for t in range(12):
    R,w=(2,1) if t%2 else (1,2); c_=rng.integers(-9,10,(R,w,4,4)); v_=rng.integers(-9,10,(R,w,4)); h_=rng.integers(-9,10,(R,w,4)); v_[R-1]=0; h_[:,w-1]=0; N=8*R*w
    S=np.array(list(itertools.product([1,-1],repeat=N)),np.int8).reshape(-1,R,w,8); v,h=S[...,:4].astype(int),S[...,4:].astype(int); E=np.einsum('nrcj,rcjk,nrck->n',v,c_,h)+(v_[:-1]*v[:,:-1]*v[:,1:]).sum((1,2,3))+(h_[:,:-1]*h[:,:,:-1]*h[:,:,1:]).sum((1,2,3))
    M=1<<(4*w); a=[np.ascontiguousarray(x,np.int32) for x in (c_,v_,h_)]; vo=np.empty((R,w,4),np.int8); ho=np.empty((R,w,4),np.int8); b=[np.empty(R*M,np.int32),np.empty(M,np.int32),np.empty(M,np.int32)]; e1=L.solve(R,w,ptr(a[0]),ptr(a[1]),ptr(a[2]),ptr(vo),ptr(ho),*map(ptr,b)); ok+=(e1==E.min())
print('brute force agreement',ok,'of 12')
if const-lb/20<746.4+1e-6 and [x[0] for x in r]==per:
    x=max((solx(P,d) for d in readsol(P.name).values()),key=lambda x:objective(P,x)); print('PROVED: upper bound 746.4; listed point value',float(objective(P,x)),'violation',float(violation(P,x)))
else: print('NOT PROVED')
