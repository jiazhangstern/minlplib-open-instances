"""reduce.py: reads the model densitymod, checks every row, and writes dm.bin (weight, 105 targets F, 105 x 384 matrix B) for tree.cpp.
Checked here: objective = w * sum |F_i - |x_i||; x_i = sum C_ij y_j (free x, equality rows with right side 0); at most one position per atom and one atom per position;
column of (atom a, position p) = z_a * B[:,p] with z_a in {.75 (53 atoms), .875 (1), 1 (7)}.
Then x = B rho with rho_p in {0, .75, .875, 1}, and rho lies in the set {.75 a + .125 b + .125 c : a,b,c in [0,1]^384, sum a <= 61, sum b <= 8, sum c <= 7}."""
import sys,re; sys.path[:0]=['.','work']; import numpy as np
from show import *
P=read('densitymod'); B=set(P.int); e=s(P.obj); w=float(re.match(r'\((\S+?)\*\(',e).group(1)); T=re.findall(r'abs\(\(([\d.e+-]+)-abs\(x(\d+)\)\)\)',e)
rest=re.sub(r'abs\(\(([\d.e+-]+)-abs\(x(\d+)\)\)\)','T',e); assert re.fullmatch(r'\(\S+\*\(T( \+ T)*\)\)',rest),rest[:200]
assert len(T)==105 and len({j for _,j in T})==105 and not any(P.g.values()); od={int(j):float(c) for c,j in T}
nz=[{j:c for j,c in r.items() if c} for r in P.J]; eq=[k for k in range(P.m) if P.cl[k]==P.cu[k]]; iq=[k for k in range(P.m) if P.cl[k]!=P.cu[k]]; assert len(eq)==105 and len(iq)==445 and all(P.cl[k]==0 for k in eq) and all(P.cu[k]==1 for k in iq)
bv=np.array(P.int); ib={j:i for i,j in enumerate(P.int)}; C=np.zeros((105,len(bv))); t=np.zeros(105); xs=[]
for a,k in enumerate(eq):
    x=[j for j in nz[k] if j not in B]; assert len(x)==1; xs.append(x[0]); t[a]=od[x[0]]
    for j,c in nz[k].items():
        if j in B: C[a,ib[j]]=-c/nz[k][x[0]]
assert len(set(xs))==105 and P.n==105+len(bv); lx=[P.l[j] for j in xs] if hasattr(P,'l') else None; print('bounds of x',None if lx is None else (min(lx),max(lx)))
sets=[frozenset(ib[j] for j in nz[k]) for k in iq]; assert all(nz[k][j]==1 for k in iq for j in nz[k])
want={frozenset(range(p*61,p*61+61)) for p in range(384)}|{frozenset(range(a,384*61,61)) for a in range(61)}; assert set(sets)==want; print('rows: at most one atom per position and one position per atom')
X=C.reshape(105,384,61); D=X[:,:,0]; z=np.array([(X[:,:,a]*D).sum()/(D*D).sum() for a in range(61)]); 
kinds=np.array([.75,.875,1.]); q=np.array([z*f for f in (.75,.875,1.)]); f=min((.75,.875,1.),key=lambda f:abs(z[:,None]*f-kinds).min(1).max()); D=D/f; z=z*f; zr=kinds[abs(z[:,None]-kinds).argmin(1)]; err=max(abs(X[:,:,a]-zr[a]*D).max() for a in range(61))
print('kinds',{float(k):int((zr==k).sum()) for k in kinds},'largest coefficient error',err); assert err<1e-14 and [(zr==k).sum() for k in kinds]==[53,1,7]
print('weight',w,'1/sum F',1/t.sum(),'error of the bound from the coefficients below',w*105*61*err)
with open(sys.argv[1] if len(sys.argv)>1 else 'dm.bin','wb') as f: np.array([w]).tofile(f); t.tofile(f); np.ascontiguousarray(D).tofile(f)
