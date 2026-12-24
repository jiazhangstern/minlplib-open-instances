"""Chimera Ising instances: recover Ising couplings J (energy min_s sum J_ij s_i s_j) with exact scaling, find the cell/side/index coordinates, write DP input."""
import sys; from fractions import Fraction as Fr; from nl import *; from mcut import qubo; from common import table
from collections import defaultdict
T=table().set_index('name')
def ising(nm):
    P=read(nm); q,s_=qubo(P); assert (s_==1)==(T.objsense[nm]=='max'); sg=-1      # qubo() returns the maximisation form; minimise its negative
    ql={k:Fr(v).limit_denominator(10**6)*sg for k,v in q.items()}; J=defaultdict(Fr); C=Fr(0)       # x=(1+s)/2, ghost spin index n carries the linear part
    bn=sorted(P.int); ren={v:i for i,v in enumerate(bn)}; n=len(bn); ql={tuple(ren[a] for a in k):v for k,v in ql.items()}
    for k,v in ql.items():
        k=tuple(sorted(set(k))) if len(k)==2 and k[0]==k[1] else tuple(sorted(k))
        if len(k)==0: C+=v
        elif len(k)==1: C+=v/2; J[k[0],n]+=v/2
        else: C+=v/4; J[k[0],n]+=v/4; J[k[1],n]+=v/4; J[k]+=v/4
    J={k:v for k,v in J.items() if v}; return P,n+1,J,C,sg
def layout(N,J):
    A=defaultdict(set); [ (A[a].add(b),A[b].add(a)) for a,b in J ]
    cellE=[(a,b) for a,b in J if any((A[a]&A[w])-{b} for w in A[b]-{a})]     # edges on a 4-cycle lie inside a K44 cell
    par=list(range(N))
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    for a,b in cellE: par[fd(a)]=fd(b)
    return A,cellE,fd
def coords(N,J,m,hub):
    """monotone map node->position 8*(m*r+c)+side*4+k consistent with Chimera adjacency; hub = field spin (excluded)"""
    nodes=[i for i in range(N) if i!=hub]; A=defaultdict(set); [(A[a].add(b),A[b].add(a)) for a,b in J if hub not in (a,b)]; nodes=[i for i in nodes if A[i] or (min(i,hub),max(i,hub)) in J] if hub is not None else [i for i in nodes if A[i]]
    M=8*m*m
    def ok(p,q):
        if p>q: p,q=q,p
        cp,cq=p//8,q//8; sp,sq=(p%8)//4,(q%8)//4
        if cp==cq: return sp!=sq
        if sp!=sq or p%4!=q%4: return False
        return (q-p==8 and cp//m==cq//m) if sp==hs else (q-p==8*m)
    sys.setrecursionlimit(10**5)
    for hs in (1,0):
        n=len(nodes); pos={}; st=[(0,0)]; i=0; ch=[0]*n; off=[0]*(n+1); steps=0
        ch=[off[0]]*1; o=[None]*n; cand=0; i=0; low=0
        while 0<=i<n and steps<5*10**6:      # iterative backtracking on nondecreasing offsets
            v=nodes[i]; base=o[i-1] if i else 0; t=base if o[i] is None else o[i]+1; done=False
            while i+t<M and t<=M-n:
                steps+=1
                if all(ok(pos[w],i+t) for w in A[v] if w in pos): done=True; break
                t+=1
            if done: o[i]=t; pos[v]=i+t; i+=1; 
            else:
                o[i]=None; pos.pop(v,None); i-=1
                if i>=0: pos.pop(nodes[i],None)
        if i==n: return pos,hs
    return None,None
def setup(nm,m):
    P,N,J,C,sg=ising(nm); D=1
    from math import gcd
    for v in J.values(): D=D*v.denominator//gcd(D,v.denominator)
    deg=defaultdict(int); [(deg.__setitem__(a,deg[a]+1),deg.__setitem__(b,deg[b]+1)) for a,b in J]; hub=max(deg,key=lambda a:deg[a]); hub=hub if deg[hub]>6 else None; pos,hs=coords(N,J,m,hub); return P,N,J,C,sg,D,hub,pos,hs
def write(nm,m,fn):
    P,N,J,C,sg,D,hub,pos,hs=setup(nm,m); assert pos,'no layout'
    # site (r,c,side,k); side "V" (coupled across rows) is 1-hs, "H" (coupled across columns) is hs
    out=[]; S=lambda p:(p//8//m,p//8%m,int((p%8)//4==hs),p%4)
    for (a,b),v in J.items():
        w=int(v*D)
        if hub in (a,b) and hub is not None: t=S(pos[a if b==hub else b]); out.append('F %d %d %d %d %d'%(*t,w))
        else:
            p,q=sorted((S(pos[a]),S(pos[b])))
            if p[:2]==q[:2]: p,q=(p,q) if p[2]==0 else (q,p); assert p[2]==0 and q[2]==1; out.append('C %d %d %d %d %d'%(p[0],p[1],p[3],q[3],w))
            elif p[2]==0: assert q==(p[0]+1,p[1],0,p[3]); out.append('V %d %d %d %d'%(p[0],p[1],p[3],w))
            else: assert q==(p[0],p[1]+1,1,p[3]); out.append('H %d %d %d %d'%(p[0],p[1],p[3],w))
    open(fn,'w').write('%d %d\n'%(len(out),int(hub is not None))+'\n'.join(out)+'\n'); return P,C,sg,D,len(pos),hub is not None,max(abs(int(v*D)) for v in J.values())
if __name__=='__main__':
    for a in sys.argv[1:]:
        nm,m=a.split(':'); P,C,sg,D,k,f,mx=write(nm,int(m),'runs/%s.chi'%nm); X=[solx(P,d) for d in readsol(nm).values()]; b=max(objective(P,x) for x in X)
        print(nm,'placed',k,'fields',f,'max|J|',mx,'| objective = %s - E/%d'%(-C*1,D) if 1 else '','listed best',b,'needs E_min',(-C-Fr(b).limit_denominator(10**6))*D)
