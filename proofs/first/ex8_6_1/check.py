"""check.py cert.txt model.nl point.sol claimed_bound : separate check (numpy, own formulas from atom positions, not from triangles).
1. the model file: objective at random feasible points = sum of pair energies.  2. for random and good clusters: S = all semidefinite sums >= 0, and E - S - c*N(N-1)(N-2)/6 = sum over triangles of the slack >= 0.  3. smallest slack over random triangles."""
import sys,numpy as np; sys.path.insert(0,'../densitymod'); from itertools import combinations; from scipy.special import eval_legendre
t=open(sys.argv[1]).read().split('\n'); k,N,L,M,R,NS=t[0].split(); N,L,M,NS,R=int(N),int(L),int(M),int(NS),float(R); c=float(t[1]); q=np.array(t[2].split(),float).reshape(-1,2); H=[]
for l in range(L+1): m,r=map(int,t[3+2*l].split()); H.append(np.array(t[4+2*l].split(),float).reshape(m,r))
V=(lambda r:r**-12-2*r**-6) if k=='lj' else (lambda r:np.exp(6-6*r)-2*np.exp(3-3*r)); NT=N*(N-1)*(N-2)/6
def psi(l,r): t_=np.exp(-r*r/R/R); a=np.arccos(np.clip(2*t_-1,-1,1)); m=len(H[l]); C=np.cos(np.arange(m)[None]*a.ravel()[:,None]); return ((t_.ravel()[:,None] if l else 1)*C)@H[l]
def S(X):
    s=0.
    for i in range(len(X)):
        d=np.delete(X,i,0)-X[i]; r=np.linalg.norm(d,axis=1); C=np.clip(d@d.T/np.outer(r,r),-1,1)
        for l in range(L+1): p=psi(l,r); s+=((p@p.T)*eval_legendre(l,C)).sum()
    D=((X[:,None]-X[None])**2).sum(2); return s+sum(a*np.exp(-D/2/g/g).sum() for g,a in q)
def E(X): return sum(V(np.linalg.norm(X[i]-X[j])) for i,j in combinations(range(len(X)),2))
def slack(a,b,c_):      # three atoms: from the sums for 3 atoms, with the diagonal parts shared out over N-2 triangles
    X=np.array([[0,0,0],[a,0,0],[(a*a+b*b-c_*c_)/2/a,max(0,b*b-((a*a+b*b-c_*c_)/2/a)**2)**.5,0]]); r=np.array([a,b,c_]); dg=2*sum((psi(l,r)**2).sum() for l in range(L+1)); g0=q[:,1].sum(); ga=sum(w*np.exp(-r*r/2/g/g).sum() for g,w in q)
    return E(X)/(N-2)-(S(X)-dg-3*g0-2*ga)-(dg+2*ga)/(N-2)-N/NT*g0-c
if __name__=='__main__':
    from nl import *; from scipy.optimize import minimize; import re
    P=read(sys.argv[2].split('/')[-1][:-3]); v={l.split()[0]:float(l.split()[1]) for l in open(sys.argv[3]) if len(l.split())==2 and not l.startswith('=')}; x=np.array([v.get(n,0.) for n in P.vn]); B=float(sys.argv[4]); g=np.random.default_rng(int(sys.argv[5]) if len(sys.argv)>5 else 1); print('library point: objective %.8f violation %.1e'%(objective(P,x),violation(P,x)),'variables',P.n)
    pos=lambda x:x[-30:].reshape(3,10).T if P.n==75 else x.reshape(3,10).T
    XY=[]
    for w in (pos,(lambda x:x[:30].reshape(3,10).T)):
        try: e=E(w(x)); print('   pair energy of the stored positions %.8f'%e); XY.append(w(x))
        except Exception as z: print(z)
    X0=min(XY,key=lambda X:abs(E(X)-objective(P,x)))
    for name,X in [('best cluster',X0)]+[('best cluster, moved %.2f'%s,X0+s*g.normal(size=X0.shape)) for s in (.01,.05,.1)]+[('random, box %.1f'%b,b*g.random((N,3))) for b in (1.,2.,3.,5.,10.,30.)]+[('chain',np.c_[np.arange(N),np.zeros((N,2))])]:
        e=E(X); s=S(X); tr=sum(slack(*[np.linalg.norm(X[i]-X[j]) for i,j in ((a,b),(a,c_),(b,c_))]) for a,b,c_ in combinations(range(N),3)); print('%-26s energy %12.5g  semidefinite sum %9.4f  E-S-c*NT %11.5g  sum of triangle slacks %11.5g'%(name,e,s,e-s-c*NT,tr),'OK' if s>-1e-9 and abs(tr-(e-s-c*NT))<1e-8*max(1,abs(e)) and tr>-1e-6 and e>B else 'PROBLEM')
    m=9.
    for _ in range(60000):
        r=np.sort(g.uniform(.45 if k=='lj' else 0.01,2.6 if g.random()<.7 else 8,3)); r[2]=min(r[2],r[0]+r[1]); m=min(m,slack(*r))
    print('smallest slack over 60000 random triangles %.2e'%m,'OK' if m>-1e-5 else 'PROBLEM')
