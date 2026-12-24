"""maxcsp-ehi-*: recover the hidden Boolean variables.  A constraint between groups g,h that forbids exactly the pairs disagreeing on shared Boolean variables."""
import sys,itertools; from collections import defaultdict,Counter; from nl import *; from show import full_poly
def load(nm):
    P=read(nm); q=full_poly(P); assert P.sense=='min' and set(q.values())=={1.} and all(len(k)==2 and k[0]!=k[1] for k in q); G=[sorted(j for j,c in P.J[k].items() if c) for k in range(P.m)]; gi={j:(i,a) for i,g in enumerate(G) for a,j in enumerate(g)}; C=defaultdict(set)
    for a,b in q: (g,i),(h,j)=sorted((gi[a],gi[b])); assert g!=h; C[g,h].add((i,j))
    return P,G,C
def recover(G,C):
    # single-variable constraints: conflict matrix is a complete "disagree" pattern of bipartitions
    par={};
    def find(x):
        s=0; r=x
        while par[r][0]!=r: s^=par[r][1]; r=par[r][0]
        return r,s
    def node(g,A):
        n=len(G[g]); A=frozenset(A); B=frozenset(range(n))-A; key=(g,)+tuple(sorted(map(tuple,(sorted(A),sorted(B))))); s=0 if tuple(sorted(A))==key[1] else 1; par.setdefault(key,(key,0)); return key,s       # canonical side 0 = key[1]
    multi=[]; one=0
    for (g,h),S in C.items():
        N={i:frozenset(j for j in range(len(G[h])) if (i,j) in S) for i in range(len(G[g]))}; T=set(N.values())
        if len(T)==2 and frozenset.union(*T)==frozenset(range(len(G[h]))) and not frozenset.intersection(*T) and all(T):
            t=sorted(T,key=sorted)[0]; A=[i for i in N if N[i]==t]                # values A of g conflict with side t of h -> A agrees with complement of t
            a,sa=node(g,A); b,sb=node(h,set(range(len(G[h])))-t); one+=1; (ra,pa),(rb,pb)=find(a),find(b)
            if ra!=rb: par[ra]=(rb,pa^sa^sb^pb)
            else: assert pa^pb==sa^sb
        else: multi.append((g,h))
    return par,find,multi,one
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,G,C=load(nm); par,find,multi,one=recover(G,C); cl=defaultdict(dict)
        for k in list(par): r,s=find(k); cl[r][k]=s
        per=Counter(k[0] for k in par); print(nm,'groups',len(G),'constraints',len(C),'single-variable',one,'other',len(multi),'Boolean classes',len(cl),'literals per group',Counter(per.values()),'class sizes',sorted(Counter(len(v) for v in cl.values()).items()))
