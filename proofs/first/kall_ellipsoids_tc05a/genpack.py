"""genpack.py bodies count seed vmax out : real packings (ellipsoids 1, 2 and for bodies=3 the ball of radius .6) in the normal form of the tree, for 'tri probe'"""
import sys,numpy as np; from scipy.optimize import minimize; import sub
B,cnt,sd,VM,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5]; r=np.random.default_rng(sd); BD=[np.array([1,1.5,2]),np.array([.7,1,1.5]),np.full(3,.6)][:B]; PR=[(0,1),(0,2),(1,2)][:1 if B==2 else 3]; f=open(out,"w",buffering=1); k=0; tr=0
while k<cnt:
    tr+=1; nq=3+3*B; nn=nq+8
    def con(x): L=x[:3]; c=x[3:nq].reshape(B,3); M=[sub.rot(q)*b for q,b in zip(np.vstack([x[nq:nn].reshape(2,4),[1,0,0,0]])[:B],BD)]; h=[np.sqrt((m**2).sum(1)) for m in M]; o=[]; [o.extend([c[i]-h[i],L-c[i]-h[i]]) for i in range(B)]; N=x[nn:].reshape(-1,3); o.append(np.array([(n@(c[i]-c[j])-np.linalg.norm(n@M[i])-np.linalg.norm(n@M[j]))/np.linalg.norm(n) for n,(i,j) in zip(N,PR)])); return np.concatenate(o)
    g=r.normal(size=nn+3*len(PR))*r.choice([0,.1,.4]); L=r.uniform(2.3,5,3); c=r.uniform(.2,.8,(B,3))*L; x=np.r_[L,c.ravel(),r.normal(size=8),np.concatenate([c[i]-c[j] for i,j in PR])]
    s=minimize(lambda z:z[0]*z[1]*z[2]+g@z,x,constraints=dict(type='ineq',fun=con),bounds=[(1,9)]*3+[(-9,9)]*(len(x)-3),method='SLSQP',options=dict(maxiter=200)); x=s.x
    if con(x).min()<-1e-8: continue
    x[:nq]*=1+1e-7
    if x[:3].prod()>VM: continue
    L=x[:3]; o=np.argsort(-L); c=x[3:nq].reshape(B,3)[:,o]; R=[sub.rot(q)[o] for q in x[nq:nn].reshape(2,4)]; N=x[nn:].reshape(-1,3)[:,o]; L=L[o]; fl=np.where(c[0]>L/2,-1.,1.); N=N*fl; q=[]
    for Q in R:
        Q=Q*fl[:,None]
        if np.linalg.det(Q)<0: Q=Q*np.array([-1,1,1])
        b=max((Q*np.array(g_) for g_ in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))),key=np.trace); t=1+np.trace(b); q+=[(b[2,1]-b[1,2])/t,(b[0,2]-b[2,0])/t,(b[1,0]-b[0,1])/t]
    w=list(L)+q
    for i in range(3):
        if i<len(N): a=int(np.argmax(abs(N[i]))); n=N[i]/abs(N[i][a]); w+=[2*a+(n[a]<0),n[(a+1)%3],n[(a+2)%3]]
        else: w+=[0,0,0]
    f.write(' '.join('%.15g'%v for v in w+[0,0,0,B])+'\n'); k+=1
print('tries',tr)
