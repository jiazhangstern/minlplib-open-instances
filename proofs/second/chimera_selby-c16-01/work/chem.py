"""lattice embedding of chimera_selby-c16-01: variable index -> qubit 128 r + 8 c + k"""
import sys; sys.path.insert(0,'.')
from show import *; import numpy as np
from fractions import Fraction as Fr
def embed():
    P=read('chimera_selby-c16-01'); p=full_poly(P); q={t:c for t,c in p.items() if len(t)==2}; adj=[[] for _ in range(P.n)]
    for (i,j) in q: adj[max(i,j)].append(min(i,j))
    def ok(a,b):      # a<b qubits
        if a//8==b//8: return a%8<4<=b%8
        if a%8!=b%8: return False
        return b-a==128 if a%8<4 else (b-a==8 and a//128==b//128)
    sys.setrecursionlimit(10000); Q=[0]*P.n; n=P.n; sol=None
    # iterative depth-first search over the gap positions
    i=0; ch=[None]*n; steps=0
    while 0<=i<n:
        lo=(Q[i-1]+1 if i else 0); start=lo if ch[i] is None else ch[i]+1; f=False
        for a in range(start,2048-(n-1-i)):
            steps+=1
            if all(ok(Q[b],a) for b in adj[i]): Q[i]=a; ch[i]=a; f=True; break
            if adj[i] and a>max(Q[b] for b in adj[i])+128: break
        if f: i+=1; 
        else: ch[i]=None; i-=1
        if i>=0 and i<n and f: ch[i]=None
        assert steps<5e7
    assert i==n; return P,p,q,Q
def lattice():
    P,p,q,Q=embed(); C=np.zeros((16,16,4,4),np.int64); V=np.zeros((16,16,4),np.int64); H=np.zeros((16,16,4),np.int64); h=np.zeros(P.n); const=p.get((),0)
    for (i,j),c in q.items():
        a,b=sorted((Q[i],Q[j])); J=round(5*c); assert abs(J-5*c)<1e-9; r,cc=a//128,a//8%16      # x=(1+s)/2: c x x' = c/4 (ss'+s+s'+1); energy units 1/20 of -objective
        J=-J
        if a//8==b//8: C[r,cc,a%8,b%8-4]+=J
        elif a%8<4: V[r,cc,a%8]+=J
        else: H[r,cc,a%8-4]+=J
        h[i]+=c/4; h[j]+=c/4; const+=c/4
    for t,c in p.items():
        if len(t)==1: h[t[0]]+=c/2; const+=c/2
    assert abs(h).max()<1e-9; return P,Q,C,V,H,const      # objective = const - E/20
def energy(C,V,H,v,h): return int((C*v[:,:,:,None]*h[:,:,None,:]).sum()+(V[:-1]*v[:-1]*v[1:]).sum()+(H[:,:-1]*h[:,:-1]*h[:,1:]).sum())
if __name__=='__main__':
    P,Q,C,V,H,const=lattice(); print('embedded; const',const,'missing qubits',sorted(set(range(2048))-set(Q)),'boundary couplers',abs(V[15]).sum(),abs(H[:,15]).sum())
    rng=np.random.default_rng(0)
    for x in [rng.integers(0,2,P.n) for _ in range(3)]+[np.array(solx(P,d)) for d in readsol(P.name).values()]:
        s=np.ones(2048,int); s[Q]=2*np.round(x).astype(int)-1; s=s.reshape(16,16,8); print(objective(P,[float(a) for a in x]),const-energy(C,V,H,s[:,:,:4],s[:,:,4:])/20,energy(C,V,H,s[:,:,:4],s[:,:,4:]))
    np.savez('work/c16.npz',C=C,V=V,H=H,Q=np.array(Q),const=const)
