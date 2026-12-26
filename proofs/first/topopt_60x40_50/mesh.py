"""mesh.py NAME: reads the topopt model (ext of topo2.py), identifies the mesh and checks EVERY element matrix and every row against the plain Q4 mesh; writes scratch/t/NAME.npz"""
import sys; sys.path[:0]=['work','.']
from topo2 import ext
import numpy as np
nm=sys.argv[1]; P,el,dof,A,f,vol,chk=ext(nm); nx,ny=60,40; E=nx*ny; assert E==len(dof)
nid=lambda r,c:r*(nx+1)+c
# element order: e = nx*r+c
fix=set((r,0,0) for r in range(ny+1))      # (row, col, xy)
if 'mbb' in nm: cand=[{(r0,nx,1)} for r0 in (0,ny)]
else: cand=[set((r,0,1) for r in range(ny+1))]
def ke():
    nu=.3; k=np.array([1/2-nu/6,1/8+nu/8,-1/4-nu/12,-1/8+3*nu/8,-1/4+nu/12,-1/8-nu/8,nu/6,1/8-3*nu/8])*4/(1-nu**2); I=[[0,1,2,3,4,5,6,7],[1,0,7,6,5,4,3,2],[2,7,0,5,6,3,4,1],[3,6,5,0,7,2,1,4],[4,5,6,7,0,1,2,3],[5,4,3,2,1,0,7,6],[6,3,4,1,2,7,0,5],[7,2,1,4,3,6,5,0]]; K=k[np.array(I)]; o=[0,1,2,3,6,7,4,5]; return K[np.ix_(o,o)]   # nodes (0,0),(1,0),(0,1),(1,1)
K0=ke()
for extra in cand:
    fx=fix|extra; idx={}; n=0
    for r in range(ny+1):
        for c in range(nx+1):
            for q in (0,1):
                if (r,c,q) not in fx: idx[r,c,q]=n; n+=1
    if n!=len(f): continue
    ok=0; er=0
    for e in range(E):
        r,c=divmod(e,nx); L=[(r,c,0),(r,c,1),(r,c+1,0),(r,c+1,1),(r+1,c,0),(r+1,c,1),(r+1,c+1,0),(r+1,c+1,1)]; k=[i for i,z in enumerate(L) if z in idx]; d=[idx[L[i]] for i in k]
        if d!=dof[e]: break
        er=max(er,abs(A[e]@A[e].T-K0[np.ix_(k,k)]).max()); ok+=1
    print(nm,'extra support',extra if len(extra)<3 else 'clamped edge','elements that match',ok,'largest difference of the stiffness matrices',er)
    if ok==E: break
else: raise SystemExit('no match')
inv={v:k for k,v in idx.items()}; ld=[(inv[i],float(v)) for i,v in enumerate(f) if v]; print('loads (row,col,xy)',ld,'volume',vol)
ck=set(); nb=0
for r,c in chk:
    v=sorted(r.items())
    if len(v)==4 and sum(r.values())==0 and all(abs(z)==1 for z in r.values()):
        i=[a for a,_ in v]; assert i[1]==i[0]+1 and i[2]==i[0]+nx and i[3]==i[0]+nx+1; s=[z for _,z in v]; assert s in ([1,-1,-1,1],[-1,1,1,-1]); ck.add((i[0],c,tuple(s)))
    else: nb+=1
print('checkerboard rows',len(ck),'elements covered',len({a for a,_,_ in ck}),{(c,s) for _,c,s in ck},'neighbour rows',nb)
np.savez('%s.npz'%nm,K0=K0,fix=np.array(sorted(fx)),load=np.array([list(a)+[v] for a,v in ld]),vol=vol,f=f)
