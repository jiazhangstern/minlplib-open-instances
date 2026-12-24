"""ngone: decode the model, assert its structure, and optimise the polygon"""
import sys; sys.path[:0]=['work','.']
from show import *; import re, numpy as np, casadi as ca, networkx as nx, json, os
P=read('ngone'); n=P.n
def quad(e):
    out={}
    def go(e,m):
        o=e[0]
        if o=='+': [go(a,m) for a in e[1:]]
        elif o=='-': go(e[1],m); go(e[2],-m)
        elif o=='neg': go(e[1],-m)
        elif o=='n': assert float(e[1])==0
        else:
            c=1.; v=[]
            def f(e,k=1):
                nonlocal c
                if e[0]=='*': f(e[1]);f(e[2])
                elif e[0]=='n': c*=float(e[1])
                elif e[0]=='v': v.append(e[1])
                elif e[0]=='neg': c=-c; f(e[1])
                elif e[0]=='^' or e[0]=='pow': assert e[2][0]=='n' and float(e[2][1])==2 and e[1][0]=='v'; v.extend([e[1][1]]*2)
                else: raise ValueError(e[0])
            f(e); k=tuple(sorted(v)); assert len(k)==2; out[k]=out.get(k,0)+m*c
    go(e,1.); return out
rows=[]; order=[]
for k in range(P.m):
    if P.con[k] and P.con[k]!=('n','0'):
        q=quad(P.con[k]); sq=[a for (a,b),c in q.items() if a==b]; cr=[(a,b) for (a,b) in q if a!=b]; assert len(sq)==4 and len(cr)==2 and all(q[a,a]==4 for a in sq) and all(q[c]==-4 for c in cr) and P.cu[k]==1 and P.cl[k]<-1e300; rows.append(cr)
    else:
        r={j:c for j,c in P.J[k].items() if c}; assert P.cl[k]==0 and sorted(r.values())==[-1,1]; order.append((min(r,key=r.get),max(r,key=r.get)))      # x_a <= x_b
G=nx.Graph(); [G.add_edge(a,b) for r in rows for a,b in r]; cc=[sorted(c) for c in nx.connected_components(G)]; assert len(cc)==2; Xs,Ys=cc; assert len(Xs)==len(Ys)==100 and len(rows)==4950
if set(a for o in order for a in o)&set(Xs): Xs,Ys=Ys,Xs
# each row pairs {x_i,x_j},{y_i,y_j}: match x to y
cand={x:set(Ys) for x in Xs}
for r in rows:
    a=[p for p in r if p[0] in G and p[0] in set(Xs)][0]; b=[p for p in r if p[0] in set(Ys)][0]
    for x in Xs:
        if x in a: cand[x]&=set(b)
assert all(len(v)==1 for v in cand.values()); mate={x:next(iter(v)) for x,v in cand.items()}; assert len(set(mate.values()))==100
seen={frozenset(((a if a[0] in mate else b)[0],(a if a[0] in mate else b)[1])) for a,b in rows}; assert len(seen)==4950
for a,b in rows:
    if a[0] not in mate: a,b=b,a
    assert {mate[a[0]],mate[a[1]]}==set(b)
O=quad(P.obj); inv={y:x for x,y in mate.items()}; M={}      # objective = sum c_ij x_i y_j
for (a,b),c in O.items():
    x,y=(a,b) if a in mate else (b,a); assert x in mate and y in inv; M[x,inv[y]]=M.get((x,inv[y]),0)+c
E={}
for (i,j),c in M.items(): assert abs(c)==.25 and M.get((j,i),0)==-c or c==0 or P.ub[i]==0 or P.ub[mate[j]]==0,(i,j,c,M.get((j,i)))
nxt={i:j for (i,j),c in M.items() if c<0}
fix=[x for x in Xs if P.ub[x]==0 and P.ub[mate[x]]==0]; print('origin point',fix,'fixed vars',[j for j in range(n) if P.ub[j]==0],'objective arcs',len(M),'negative arcs i->next',len(nxt)); chain=[fix[0]]
Do=nx.DiGraph(order); path=nx.dag_longest_path(Do); print('ordered block is','Y' if path[0] in inv else 'X','chain length',len(path)); 
c=nxt.get(fix[0]); cyc=[]; cur=min(nxt) if c is None else fix[0]
print('missing reverse arcs',[(i,j,c) for (i,j),c in M.items() if (j,i) not in M]); 
und=nx.Graph(); und.add_edges_from(M); print('objective graph: nodes',und.number_of_nodes(),'edges',und.number_of_edges(),'cycle',[len(c) for c in nx.cycle_basis(und)][:3])
lab=[inv[y] for y in path] if path[0] in inv else path; print('order along chain follows objective neighbours',all(und.has_edge(a,b) for a,b in zip(lab,lab[1:])),'orientation signs',{M.get((a,b)) for a,b in zip(lab,lab[1:])},len(lab),'others',[x for x in Xs if x not in lab])
json.dump(dict(chain=lab,mate={str(k):v for k,v in mate.items()},origin=fix[0]),open('work/ng.json','w')); print('bounds of the fixed coordinate',[(j,P.lb[j],P.ub[j]) for j in range(n) if P.ub[j]<1e9])
