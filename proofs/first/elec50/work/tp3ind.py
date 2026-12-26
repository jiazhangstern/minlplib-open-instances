"""second evaluation of a three-point certificate that shares no code with tp3b.py / tp3check.py: real points x,y,z on the sphere, spherical functions from scipy, angles from vectors.
1. compares g with the checker's values, 2. smallest relative slack 1-g/f over random triples (uniform, clustered, close to the spacing of N points, and local search from the worst ones), 3. value of the constant B from the stored numbers.
python tp3ind.py CERT.npz EPS [millions of triples] [seed]      a sample only; the proof is tp3check.py"""
import sys,time,numpy as np; from scipy.special import sph_legendre_p,eval_legendre
z=np.load(sys.argv[1]); eps=float(sys.argv[2]); mil=float(sys.argv[3]) if len(sys.argv)>3 else 1.; rg=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 5)
N,dL,d3=(int(z[k]) for k in('N','dL','d3')); a=z['a']; G=[z['G%d'%k] for k in range(d3+1)]; assert (a[1:]>=0).all()
def Pb(k,c): t=np.arccos(np.clip(c,-1,1)); return np.stack([np.reshape(sph_legendre_p(l,k,t),len(t)) for l in range(k,d3+1)],1)*np.sqrt(2*np.pi)*(-1)**k      # normalised on [-1,1]
o=Pb(0,np.array([1.]))[0]
def pairs(c):
    r=sum(a[l]*eval_legendre(l,c) for l in range(dL+1)); e=(o@G[0]); L0=Pb(0,c)@G[0]; r=r+2*(L0@e)/(3*(N-2))
    for k in range(d3+1): r=r+((Pb(k,c)@G[k])**2).sum(1)/(3*(N-2))
    return r
def dih(p,q,r):     # angle at p between the arcs to q and r
    u=q-(p*q).sum(1)[:,None]*p; v=r-(p*r).sum(1)[:,None]*p; return np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),(u*v).sum(1))
def g(X):
    x,y,w=X[:,0],X[:,1],X[:,2]; c1,c2,c3=(x*y).sum(1),(x*w).sum(1),(y*w).sum(1); r=pairs(c1)+pairs(c2)+pairs(c3); h=[dih(x,y,w),dih(y,x,w),dih(w,x,y)]
    for k in range(d3+1): A,B,C=(Pb(k,c)@G[k] for c in(c1,c2,c3)); r+=((A*B).sum(1)*np.cos(k*h[0])+(A*C).sum(1)*np.cos(k*h[1])+(B*C).sum(1)*np.cos(k*h[2]))/3
    return r
def f(X): return sum(1/np.linalg.norm(X[:,i]-X[:,j],axis=1) for i,j in((0,1),(0,2),(1,2)))
un=lambda X:X/np.linalg.norm(X,axis=-1,keepdims=True)
def draw(n,kind):
    X=un(rg.normal(size=(n,3,3)))
    if kind==0: return X
    R=3.813/np.sqrt(N); s=(R*rg.uniform(.8,1.2,n) if kind==1 else np.exp(rg.uniform(np.log(.02),np.log(2.),n)))[:,None]; t=(R*rg.uniform(.8,2.8,n) if kind==1 else np.exp(rg.uniform(np.log(.02),np.log(2.),n)))[:,None]
    for i,q in((1,s),(2,t)): u=X[:,i]-(X[:,i]*X[:,0]).sum(1)[:,None]*X[:,0]; u=un(u); X[:,i]=np.cos(q)*X[:,0]+np.sin(q)*u
    return X
B=((N*N-N)*a[0]-N*a[1:].sum()-N/(3*(N-2))*((o@G[0])**2).sum())/2; print('B %.6f  B/(1+eps) %.6f'%(B,B/(1+eps)),flush=True); t0=time.time(); n=20000; W=[];ms=1.;m=0
while m<mil*1e6:
    X=draw(n,(m//n)%3); s=1-g(X)/f(X); i=np.argsort(s)[:200]; W.append((s[i],X[i])); ms=min(ms,s.min()); m+=n
s=np.concatenate([w[0] for w in W]); X=np.vstack([w[1] for w in W]); i=np.argsort(s)[:4000]; s,X=s[i],X[i]; print('triples',m,'smallest slack in the sample %.3e'%ms,'%.0fs'%(time.time()-t0),flush=True); h=.02
for q in range(40):
    Y=un(X+h*rg.normal(size=X.shape)); v=1-g(Y)/f(Y); b=v<s; X[b]=Y[b]; s[b]=v[b]; h*=.85 if b.mean()<.2 else 1.
print('after local search %.3e'%s.min(),'(allowed: above %.1e)'%-eps,'OK' if s.min()>-eps else 'VIOLATED','%.0fs'%(time.time()-t0))
sys.path[:0]=['work','.']; from tp3check import Cert; c=Cert(sys.argv[1]); d=[]
for A,Bb,H in rg.uniform([.2,.2,.1],[3,3,3],(300,3)):
    x=np.array([0,0,1.]); y=np.array([np.sin(A),0,np.cos(A)]); w=np.array([np.sin(Bb)*np.cos(H),np.sin(Bb)*np.sin(H),np.cos(Bb)]); d.append(abs(g(np.array([[x,y,w]]))[0]-c.g(np.array([A]),np.array([Bb]),np.array([H]))[0][0,0,0]))
print('largest difference from the checker at 300 triples %.1e'%max(d),'| B of the checker %.6f'%c.B)
