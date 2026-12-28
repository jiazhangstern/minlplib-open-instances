"""ellcheck.py file.sol : the ellipsoid packing without the equations of the model. Reads box, centres and shape matrices; checks semi-axes, walls and, for each pair, a separating plane (own search of the best normal)."""
import sys,numpy as np; from scipy.optimize import minimize
d={a:float(b) for a,b in (l.split() for l in open(sys.argv[1]))}; from pathlib import Path; sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'nl.py').exists()))); from nl import read
P=read('kall_ellipsoids_tc05a'); X=np.array([d.get(v,0.) for v in P.vn]); AX=np.array([[1,1.5,2],[.7,1,1.5],[.6,.8,1],[.5,.75,.9],[.3,.6,.8]]); L=X[255:258]; C=X[258:273].reshape(5,3); S=[np.linalg.inv((M+M.T)/2) for M in X[:45].reshape(5,3,3)]
ax=max(abs(np.sort(np.sqrt(np.linalg.eigvalsh(s)))-a).max() for s,a in zip(S,AX)); h=np.array([np.sqrt(np.diag(s)) for s in S]); wall=min((C-h).min(),(L-C-h).min()); g=[]
for i in range(5):
    for j in range(i):
        D=C[i]-C[j]; f=lambda n:-(n@D-np.sqrt(n@S[i]@n)-np.sqrt(n@S[j]@n))/np.sqrt(n@n); g.append(max(-minimize(f,D+e,method='BFGS',options=dict(gtol=1e-12)).fun for e in np.r_[np.zeros((1,3)),np.random.default_rng(1).normal(size=(6,3))*.5]))
print('box',L,'volume %.10f'%L.prod(),'objvar',d['objvar'],'semi-axes off by %.1e'%ax,'walls %.1e'%wall,'smallest pair gap %.1e'%min(g),'OK' if ax<1e-8 and wall>-1e-9 and min(g)>-1e-8 and abs(L.prod()-d['objvar'])<1e-7 else 'PROBLEM')
