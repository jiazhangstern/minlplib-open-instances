# own evaluation, rows built as one sparse matrix instead of by hand; dual bound = b.y + sum min over boxes
import numpy as np, scipy.sparse as sp
d=np.load('sp.npz'); W,Q,F=d['W'],d['Q'],d['F']; n,m=960,737; Z=np.load('cert.npz'); y=Z['y'].copy(); C=Z['C']; I=sp.eye(n); O=sp.csr_matrix((n,n)); OU=sp.csr_matrix((n,m)); D=lambda v:sp.diags(np.full(n,v)); k=len(C); e=C[:,0].astype(int); p,q=C[:,1],C[:,2]; r=np.arange(k); E=lambda v:sp.csr_matrix((v,(r,e)),(k,n))
A=sp.vstack([sp.hstack([W,-I,O,O,O]),sp.hstack([sp.csr_matrix((m,m+n)),Q,sp.csr_matrix((m,2*n))])]+[sp.hstack([OU,D(-a),I,D(-s),O]) for a,s in ((1,-12.5),(10,25),(10,-12.5),(1,25))]+[sp.hstack([-F[None,:],sp.csr_matrix((1,3*n)),np.full((1,n),.025)]),sp.hstack([sp.csr_matrix((k,m)),E((-20*p+20*q)/9),E((2*p-20*q)/9),E((-p*p+10*q*q)/9),E(np.ones(k))])]).tocsr()
b=np.r_[np.zeros(n),F,np.full(n,12.5),np.full(n,-250.),np.full(n,125.),np.full(n,-25.),0.,(-10*p*p+10*q*q)/9]; s=np.r_[np.zeros(n+m),np.ones(2*n),-np.ones(2*n),-1.,np.ones(k)]; y=np.where(s>0,np.maximum(y,0),np.where(s<0,np.minimum(y,0),y)); c=np.r_[np.zeros(m+2*n),np.ones(n),np.zeros(n)]; lo=np.r_[np.full(m,-15.),np.full(n,-12.5),np.full(n,-125.),np.ones(n),np.zeros(n)]; hi=np.r_[np.full(m,15.),np.full(n,25.),np.full(n,250.),np.full(n,10.),np.full(n,6250.)]
g=c-A.T@y; B=b@y+np.minimum(g*lo,g*hi).sum(); print('own bound %.6f -> %d units, cost %d; size of the terms %.1e'%(B,np.ceil(B-1e-6),5000*np.ceil(B-1e-6),abs(b*y).sum()+np.maximum(abs(g*lo),abs(g*hi)).sum()))
rng=np.random.default_rng(1); w=9
for t in range(300):      # rows hold for random members: true f=as, y=as^2 (rows without equilibrium)
    a=rng.uniform(1,10,n); st=rng.uniform(-12.5,25,n); x=np.r_[np.zeros(m),st,a*st,a,a*st*st]; v=(A[n+m:]@x-b[n+m:])*s[n+m:]; v[4*n]=0; w=min(w,v.min())
print('smallest slack of the member rows at 300 random states %.2e'%w)
