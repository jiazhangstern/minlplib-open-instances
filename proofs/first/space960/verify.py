"""verify.py DATA(sp.npz) [folder with sp_best_*.npy] : independent evaluation of the bound for space960 from cert.npz (numpy only; the LP solver is not trusted).
Every feasible design satisfies, with s = W u, f_e = a_e s_e, Q f = F, Q = c W^T, c = .025, a_e in [1,10], s_e in [-12.5,25], |u| <= 15:
 (1) W u - s = 0, (2) Q f = F, (3) the four McCormick rows of f = a s,
 (4) F.u = c sum f_e s_e, so with y_e = a_e s_e^2:  c sum y_e <= F.u,
 (5) 9 y >= 2p(10s-f) - p^2(10-a) + 10 (2q(f-s) - q^2(a-1)) for all p, q, because 10s-f = (10-a)s, f-s = (a-1)s, 2ps - p^2 <= s^2 and (10-a) + 10(a-1) = 9a.
Weights of the right sign on these rows give  sum a_e >= constant + sum_j min over the box of (reduced cost_j * x_j).  Any weights are allowed."""
import numpy as np,sys,glob
d=np.load(sys.argv[1]); W,Q,F=d['W'],d['Q'],d['F']; n,m=960,737; c=.025; Z=np.load('cert.npz'); y=Z['y']; C=Z['C']; ce=C[:,0].astype(int); p,q=C[:,1],C[:,2]
err=abs(Q-c*W.T).max(); assert err<1e-9 and W.shape==(n,m)
def bound(y,show=None):
    k=0; y1=y[k:k+n]; k+=n; y2=y[k:k+m]; k+=m; mc=[]
    for aa,ss,sg in ((1.,-12.5,1),(10.,25.,1),(10.,-12.5,-1),(1.,25.,-1)): v=y[k:k+n]; k+=n; mc.append((aa,ss,np.maximum(v,0) if sg>0 else np.minimum(v,0)))
    ye=min(0.,y[k]); k+=1; yc=np.maximum(y[k:],0)/9; assert len(yc)==len(ce)
    ru=-(W.T@y1)+ye*F; rs=y1.copy(); rf=-(Q.T@y2); ra=np.ones(n); ry=np.full(n,-ye*c); const=float(F@y2)
    for aa,ss,v in mc: rs+=aa*v; rf-=v; ra+=ss*v; const+=float((-aa*ss*v).sum())
    # row (5) times yc : 9y - 2p(10s-f) + p^2(10-a) - 20q(f-s) + 10q^2(a-1) >= 0
    np.add.at(ry,ce,-9*yc); np.add.at(rs,ce,yc*(20*p-20*q)); np.add.at(rf,ce,yc*(-2*p+20*q)); np.add.at(ra,ce,yc*(p*p-10*q*q)); const+=float((yc*(-10*p*p+10*q*q)).sum())
    box=lambda r,l,h: float(np.minimum(r*l,r*h).sum()); B=const+box(ru,-15.,15.)+box(rs,-12.5,25.)+box(rf,-125.,250.)+box(ra,1.,10.)+box(ry,0.,6250.)
    L=[]
    for a in show or []: u=np.linalg.solve(Q@(a[:,None]*W),F); s=W@u; f=a*s; L.append((a.sum(),const+ru@u+rs@s+rf@f+ra@a+ry@(a*s*s),abs(u).max(),s.min(),s.max()))
    return B,L
D=[np.load(f).astype(float) for f in sorted(glob.glob(sys.argv[2]+'/sp_best_*.npy'))] if len(sys.argv)>2 else []
B,L=bound(y,D); N=int(np.ceil(B-1e-6)); print('proved: sum of areas >= %.6f, so at least %d units, cost >= %d'%(B,N,5000*N))
for l in L: print('design of cost %d: weighted value %.4f (must lie between the bound and the cost: %s), max |u| %.4f, s in [%.4f, %.4f]'%(l[0],l[1],B-1e-6<=l[1]<=l[0]+1e-6,*l[2:]))
g=np.random.default_rng(0); w=[]
for t in range(200):
    B2,L2=bound(y+g.normal(size=len(y))*abs(y)*10**g.uniform(-3,0),D[:1]); w.append(B2)
    if L2: assert B2<=L2[0][1]+1e-6<=L2[0][0]+2e-6
print('200 disturbed sets of multipliers: largest bound %.4f (not above the best), every one below the weighted value of a real design'%max(w))
