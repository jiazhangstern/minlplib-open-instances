"""mkcert.py NAME STATE.npz CERT.npz [WALL.npz]: turns the state of opt2.py into plain multipliers for tverify.py (patches in row order)"""
import sys; a=sys.argv; sys.argv=[a[0]]; import opt2; from opt2 import *
nm,st,out=a[1:4]; W=np.load(a[4]) if len(a)>4 else None; opt2.nm=nm; o=P2(nm,'mbb' in nm,None if W is None else W['w'],None if W is None else W['be']); x=np.load(st)['x']; nE=5*E; q=nE+1; b=q+20*o.np; c=b+4*o.np; dz=c+nE
M=sum(p*r for p,r in zip(x[dz:]*.05,BM)); o.setM(M); y=(o.GG.solve(o.G@(x[:nE]*.05)),x[nE]*1e-3,o.cen(x[q:b].reshape(-1,5)*.01),o.cen(x[b:c]*2e-3),o.proj(x[c:dz]*.05)); print('bound',o.boundM(*y)[0])
# row order of the patches: node r*(nx+1)+c
order=np.zeros(o.np,int); k=0
if W is None: ix=np.concatenate([np.nonzero(~o.left)[0],np.nonzero(o.left)[0]])
else: ix=np.concatenate([np.arange(cc,o.np,nx+1) for cc in range(nx+1)])
mu=np.zeros((o.np,4,5)); et=np.zeros((o.np,4)); mu[ix]=y[2].reshape(-1,4,5); et[ix]=y[3].reshape(-1,4); d=dict(v=y[0],lam=y[1],mu=mu,eta=et,fs=y[4],M=M)
if W is not None: d.update(w=W['w'],be=W['be'])
np.savez_compressed(out,**d)
