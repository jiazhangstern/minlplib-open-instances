"""independent verification of the single-row layout certificates.  python sdpver.py N
claim: value(order) >= half + K + sum yd - sum y3 - sum lam - N*mu, where M = C - Diag(yd) - A3*(y3) - B*(lam) and M + mu I is PSD.
All matrix entries are exact doubles (multiples of 2^-24); PSD by floating Cholesky of M+mu I-c I with c >> (n+1)u tr (Rump 2006)."""
import sys,itertools,numpy as np; from fractions import Fraction as Fr; sys.path[:0]=['prior/scripts','work','.']
n=int(sys.argv[1]); L=open('runs/faclay%d.dat'%n).read().split('\n'); l=[int(v) for v in L[1].split()]; c=np.array([[int(v) for v in r.split()] for r in L[2:2+n]],dtype=np.int64); assert (c==c.T).all()
z=np.load(sys.argv[2] if len(sys.argv)>2 else 'work/sdp_%d_cert.npz'%n); G=2.**-20; N=n*(n-1)//2; ix=-np.ones((n,n),int); k=0
for i in range(n):
    for j in range(i+1,n): ix[i,j]=ix[j,i]=k; k+=1
yd=np.round(z['yd']/G)*G; y3=np.round(z['y3']/G)*G; lam=np.maximum(0,np.ceil(z['lam']/G)*G); E,sg=z['E'],z['sg']; P=lambda a,b:ix[a,b]
# C: 4*C is integer
C4=np.zeros((N,N),dtype=np.int64); K2=0; la=np.array(l)
for m in range(n):
    s=np.where(m<np.arange(n),1,-1); q=[i for i in range(n) if i!=m]; w=c[np.ix_(q,q)]*l[m]; K2+=int(np.triu(w,1).sum()); r=ix[m,q]; S=np.outer(s[q],s[q])*w; np.fill_diagonal(S,0); C4[np.ix_(r,r)]-=S
assert (C4==C4.T).all() and (np.diag(C4)==0).all()           # value_between = K2/2 + y'C4 y/4
# constraint validity
T=np.array([(ix[i,j],ix[i,k_],ix[j,k_]) for i,j,k_ in itertools.combinations(range(n),3)]); assert len(T)==len(y3)
for p in itertools.permutations(range(3)):
    pos=np.argsort(p); y=lambda a,b:1 if pos[a]<pos[b] else -1; assert y(0,1)*y(1,2)-y(0,1)*y(0,2)-y(0,2)*y(1,2)==-1 and abs(y(0,1)+y(1,2)-y(0,2))==1
sg=sg.astype(int); assert (abs(sg)==1).all(); a,b,a2,c1,b2,c2=E.T; tri=(a==a2)&(b==b2)&(c1==c2)&(a!=b)&(a!=c1)&(b!=c1)&(sg.prod(1)==1); tk={tuple(t) for t in T.tolist()}; ls=np.array([bool(t) or (e[1]==e[3]==e[5] and (e[0],e[4],e[2]) in tk and s[0]==s[1]==-s[2]) for t,e,s in zip(tri,E.tolist(),sg.tolist())]); assert ls.all(); print('N',N,'cuts',len(E),'triangle',int(tri.sum()),'lovasz-schrijver',int((ls&~tri).sum()),'all valid; active',int((lam>0).sum()),flush=True)
M=C4/4.; M[np.arange(N),np.arange(N)]-=yd; h=y3/2
for (i,j,v) in ((0,2,1),(0,1,-1),(1,2,-1)): np.subtract.at(M,(T[:,i],T[:,j]),v*h); np.subtract.at(M,(T[:,j],T[:,i]),v*h)
for u in range(3): v=lam*sg[:,u]/2; np.subtract.at(M,(E[:,2*u],E[:,2*u+1]),v); np.subtract.at(M,(E[:,2*u+1],E[:,2*u]),v)
assert (M==M.T).all() and (M*2**24==np.round(M*2**24)).all() and abs(M).max()<2**28
lm=np.linalg.eigvalsh(M)[0]; tr=abs(np.diag(M)).sum()+2*N*abs(lm); cc=100*(N+2)*2.**-53*tr; mu=max(0.,-lm)*(1+1e-9)+3*cc+1e-5; mu=np.ceil(mu/G)*G; A=M+mu*np.eye(N); assert np.trace(A)<=tr*1.01+N; A[np.arange(N),np.arange(N)]-=cc; np.linalg.cholesky(A); print('lambda_min',lm,'mu',mu,'safety shift',cc,'Cholesky succeeded',flush=True)
ex=lambda v:sum(int(t) for t in np.round(v/G).astype(object)); lowb=Fr(K2,2)+Fr(ex(yd)-ex(y3)-ex(lam),2**20)-N*Fr(mu)
from srflp import load; P_,n_,l2,cd,D,K0,model,zz=load('faclay%d'%n); assert list(l2)==l and all(int(c[i,j])==v for (i,j),v in cd.items()); bd=lowb/D+K0
rng=np.random.default_rng(3); best=np.load('work/fac_%d_1.npy'%n)
for t,p in enumerate([best]+[rng.permutation(n) for _ in range(6)]):
    pos=np.argsort(p); y=np.where(pos[:,None]<pos[None],1,-1)[np.triu_indices(n,1)].astype(np.int64); v=Fr(K2,2)+Fr(int(y@C4@y),4); val=model([int(q) for q in p])[0]; assert v/D+K0==val; sl=float(v-lowb); rs=y@(M@y)+N*mu+(lam*((y[E[:,0]]*y[E[:,1]]*sg[:,0]+y[E[:,2]]*y[E[:,3]]*sg[:,1]+y[E[:,4]]*y[E[:,5]]*sg[:,2])+1)).sum(); assert sl>=0 and abs(sl-rs)<1e-3,(sl,rs)
    if t==0: ub=val
print('faclay%d'%n,'verified lower bound',float(bd),'best order',float(ub),'relative gap',float((ub-bd)/bd)); np.savez_compressed('work/sdpver_%d.npz'%n,yd=yd,y3=y3,lam=lam,E=E,sg=sg,mu=mu,bound=float(bd))
