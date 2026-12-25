"""independent test of the constant B of a certificate: for a set of N points, sum over all triples of g, divided by N-2, must be at least B.   g is evaluated here directly from the definition
(three-point kernel as in Cohn and Woo: sum over k of <F_k, symmetrised Y_k(u,v,t)>), without the program parts used in the search.   python tp3sum.py CERT.npz [POINT.sol]"""
import sys,numpy as np; from numpy.polynomial import legendre as Lg
z=np.load(sys.argv[1]); N,dL,d3=(int(z[k]) for k in('N','dL','d3')); a=z['a']; F=[z['G%d'%k]@z['G%d'%k].T for k in range(d3+1)]
sys.path[:0]=['work','.']; from tp3check import Cert; c=Cert(sys.argv[1]); print('B from the checker %.6f'%c.B)
from itertools import combinations
def allg(X):                        # g over all triples; sides as angles, the angle phi between the sides a and b
    G=np.clip(X@X.T,-1,1); I=np.array(list(combinations(range(N),3))); u,v,t=G[I[:,0],I[:,1]],G[I[:,0],I[:,2]],G[I[:,1],I[:,2]]; A,B=np.arccos(u),np.arccos(v); co=np.clip((t-u*v)/np.sqrt((1-u*u)*(1-v*v)),-1,1); H=np.arccos(co); s=0.; E=0.
    for i in range(0,len(A),20000):
        q=slice(i,i+20000); s+=gdiag(A[q],B[q],H[q]).sum(); E+=(1/np.sqrt(2-2*u[q])+1/np.sqrt(2-2*v[q])+1/np.sqrt(2-2*t[q])).sum()
    return s/(N-2),E/(N-2)
from tp3b import leg,P0
def gdiag(A,B,H):                   # like Cert.g but point by point
    ca,cb=np.cos(A),np.cos(B); sa,sb=np.sin(A),np.sin(B); t=np.clip(ca*cb+sa*sb*np.cos(H),-1,1); st=np.sqrt(1-t*t); n=c.pd; r=(P0(n,ca)+P0(n,cb)+P0(n,t))@c.pc; cy=np.clip((cb-ca*t)/(sa*st),-1,1); cz=np.clip((ca-cb*t)/(sb*st),-1,1)
    for k,f in enumerate(F):
        La,Lb,Lt=leg(k,d3,ca),leg(k,d3,cb),leg(k,d3,t); r+=(((La@f)*Lb).sum(1)*np.cos(k*H)+((La@f)*Lt).sum(1)*np.cos(k*np.arccos(cy))+((Lb@f)*Lt).sum(1)*np.cos(k*np.arccos(cz)))/3
    return r
g=np.random.default_rng(1)
def rnd(kind):
    X=g.normal(size=(N,3)); X/=np.linalg.norm(X,axis=1)[:,None]
    if kind=='cap': X[:,2]=np.abs(X[:,2])+1; X/=np.linalg.norm(X,axis=1)[:,None]
    return X
L=[('uniform random',rnd('u')),('points in a cap',rnd('cap'))]
i=np.arange(N)+.5; ph=np.pi*(1+5**.5)*i; zz=1-2*i/N; L.append(('spiral',np.stack([np.sqrt(1-zz*zz)*np.cos(ph),np.sqrt(1-zz*zz)*np.sin(ph),zz],1)))
if len(sys.argv)>2:
    d={l.split()[0]:float(l.split()[1]) for l in open(sys.argv[2]) if len(l.split())>1}; v=np.array([d.get('x%d'%(j+1),0.) for j in range(3*N)]); X=v.reshape(3,N).T; X=X if abs(np.linalg.norm(X,axis=1)-1).max()<1e-6 else v.reshape(N,3); print('norm error',abs(np.linalg.norm(X,axis=1)-1).max()); L.append(('best known point',X))
for n,X in L: s,E=allg(X); print('%-18s sum of g / (N-2) = %.6f  (must be >= B: %s)   energy %.6f'%(n,s,s>=c.B-1e-6,E),flush=True)
