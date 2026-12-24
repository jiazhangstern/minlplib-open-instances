"""exact verification of the Lagrangian bound for telecomsp (integers only). independent of tellag.cpp"""
import heapq,numpy as np,random; from fractions import Fraction as Fr
L=open('work/tel.txt').read().split('\n'); K=156; A=[l.split() for l in L[1:103]]; T=[int(a[0]) for a in A]; H=[int(a[1]) for a in A]; lk=[int(a[2]) for a in A]; c10=[Fr(a[3])*10 for a in A]; assert all(v.denominator==1 for v in c10); c10=[int(v) for v in c10]; D=[tuple(int(t) for t in l.split()[:3]) for l in L[103:103+K]]
Q=2**20; PI=np.fromfile('certificates/tel_pi_d.bin').reshape(102,51); pi=np.floor(PI*10*Q).astype(np.int64)            # units 1/(10*2^20)
pi=np.maximum(pi,0); C=[v*Q for v in c10]
for a in range(102): assert sum(int(v) for v in pi[a])<=C[a]
pi=[[int(v) for v in r] for r in pi]; out=[[a for a in range(102) if T[a]==v] for v in range(27)]; tot=0; npaths=0
def dij(s,t,w,ban):
    d={s:0}; h=[(0,s)]
    while h:
        x,v=heapq.heappop(h)
        if v==t: return x
        if x>d[v]: continue
        for a in out[v]:
            if lk[a] in ban: continue
            y=x+w[a]
            if y<d.get(H[a],1<<62): d[H[a]]=y; heapq.heappush(h,(y,H[a]))
    return None
for k,(s,t,dd) in enumerate(D):
    assert dd%2==0; dist=[None]*27; dist[t]=0
    for _ in range(27):
        for a in range(102):
            if dist[H[a]] is not None and (dist[T[a]] is None or dist[T[a]]>dist[H[a]]+C[a]): dist[T[a]]=dist[H[a]]+C[a]
    best=None; st=[(s,0,(),frozenset([s]))]; P=[]
    # best-first enumeration of simple working paths by cost + remaining distance
    hp=[(dist[s],0,s,0,(),frozenset([s]))]; cnt=1
    while hp:
        lbd,_,v,cost,arcs,vis=heapq.heappop(hp)
        if best is not None and lbd>=best: break
        if v==t:
            npaths+=1; w=[0]*102; es=[a for a in arcs if a<51]
            for a in range(102): r=pi[a]; w[a]=sum(r[e] for e in es)
            b=dij(s,t,w,{lk[a] for a in arcs})
            if b is not None and (best is None or cost+b<best): best=cost+b
            continue
        for a in out[v]:
            if H[a] not in vis and dist[H[a]] is not None: hp_=cost+C[a]; heapq.heappush(hp,(hp_+dist[H[a]],cnt,H[a],hp_,arcs+(a,),vis|{H[a]})); cnt+=1
    tot+=best*(dd//2)
bound=Fr(tot,10*Q); print('exact Lagrangian bound',float(bound),'working paths examined',npaths)
import glob,os
def cost(fn):
    R=[[int(t) for t in l.split()][1:] for l in open(fn)]; r=np.zeros((102,51),int); W=0
    for k in range(K):
        w,b=R[2*k],R[2*k+1]; d=D[k][2]//2; W+=d*sum(c10[a] for a in w)
        for a in b:
            for e in w:
                if e<51: r[a,e]+=d
    return Fr(int(W+sum(c10[a]*int(r[a].max()) for a in range(102))),10)
V=[float(cost(f)) for f in glob.glob('work/tel_best_*.txt')]; print('all stored solutions above the bound:',all(v>=bound for v in V),len(V),min(V))
