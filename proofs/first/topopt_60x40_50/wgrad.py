"""wgrad.py STATE WALL OUT: derivatives of the cantilever bound with respect to the column weights w and beta (for wall.py)"""
import sys; a=sys.argv; sys.argv=[a[0]]; import opt2; from opt2 import *
nm='topopt-cantilever_60x40_50'; W=np.load(a[2]); o=P2(nm,False,W['w'],W['be']); x=np.load(a[1])['x']; nE=5*E; q=nE+1; b=q+20*o.np; c=b+4*o.np; dz=c+nE
M=sum(p*r for p,r in zip(x[dz:]*.05,BM)); o.setM(M); y=(o.GG.solve(o.G@(x[:nE]*.05)),x[nE]*1e-3,o.cen(x[q:b].reshape(-1,5)*.01),o.cen(x[b:c]*2e-3),o.proj(x[c:dz]*.05)); print('bound',o.boundM(*y,3e-6)[0])
ga=np.array([(o.DC[k]*M).sum() for k in range(nx+1)]); gb=np.zeros(nx)
for k in range(nx+1):
    for s,(xx,yy) in enumerate(X4):
        if 0<=k-1+xx<nx: gb[k-1+xx]+=(np.diag(o.DC[k])[5*s:5*s+5]*o.Kp).sum()/4
print('gain by column',ga.round(4)[:12],'...',ga.sum()); print('loss by damping',gb.round(4)[:12]); np.savez(a[3],a=ga,b=gb)
