"""parse mpbp_* into a time-expanded blending network"""
import sys; sys.path.insert(0,'HOME/minlplib_B_local')
from show import *; import collections, re
def lin(e,P,acc,s=1.0,bil=None):
    """flatten into bilinear terms {(i,j):c}"""
    o=e[0]
    if o=='n':
        assert float(e[1])==0; return
    if o=='+':
        for a in e[1:]: lin(a,P,acc,s)
    elif o=='-': lin(e[1],P,acc,s); lin(e[2],P,acc,-s)
    elif o=='neg': lin(e[1],P,acc,-s)
    elif o=='*':
        a,b=e[1],e[2]
        if a[0]=='v' and b[0]=='v': t=(min(a[1],b[1]),max(a[1],b[1])); acc[t]=acc.get(t,0)+s
        elif a[0]=='n': lin(b,P,acc,s*float(a[1]))
        elif b[0]=='n': lin(a,P,acc,s*float(b[1]))
        else: raise ValueError(e)
    else: raise ValueError(e)
class Net: pass
def parse(nm):
    P=read(nm); N=Net(); N.P=P; N.name=nm; B=set(P.int); nz=lambda r:{j:c for j,c in r.items() if c}
    N.bal=[]; N.qual=[]; N.ex=[]; N.lo={}; N.up={}; N.cq=[]
    N.J=[nz(r) for r in P.J]
    for k in range(P.m):
        r=N.J[k]; acc={}
        if P.con[k]: lin(P.con[k],P,acc)
        acc={t:c for t,c in acc.items() if c}
        if acc: N.qual.append((k,acc,r,P.cl[k],P.cu[k])); continue
        if P.cl[k]==P.cu[k]: N.bal.append(k); continue
        bs=[j for j in r if j in B]; cs=[j for j in r if j not in B]
        if len(bs)==2 and not cs: assert P.cu[k]==1 and P.cl[k]==-math.inf; N.ex.append(tuple(sorted(bs))); continue
        assert len(bs)==1 and len(cs)==1 and P.cl[k]==-math.inf,(k,r)
        N.cq.append((k,cs[0],r[cs[0]],bs[0],r[bs[0]],P.cu[k]))
    return N
def net(N):
    P=N.P; B=set(P.int); tail={}; head={}
    for i,k in enumerate(N.bal):
        for j,c in N.J[k].items():
            assert j not in B
            if c==1: assert j not in tail; tail[j]=i
            elif c==-1: assert j not in head; head[j]=i
            else: raise ValueError(c)
    N.tail,N.head=tail,head
    N.fb={}; N.cbin=[]
    for k,j,c,b,d,u in N.cq:
        if j in tail: 
            if c==1: assert u==0; N.up[j]=(b,-d)
            else: assert u==0; N.lo[j]=(b,d/(-c)); 
            N.fb.setdefault(j,b); assert N.fb[j]==b
        else: N.cbin.append((k,j,c,b,d,u))
    flows=set(N.fb); inv=[j for j in tail if j not in flows and j in head]
    # node grouping through inventory arcs
    nxt={tail[j]:(head[j],j) for j in inv}; prv={head[j]:tail[j] for j in inv}; N.node={}; N.time={}; g=0; N.chains=[]
    for i in range(len(N.bal)):
        if i in prv: continue
        c=[i]; 
        while c[-1] in nxt: c.append(nxt[c[-1]][0])
        N.chains.append(c)
        for t,a in enumerate(c): N.node[a]=len(N.chains)-1; N.time[a]=t
    return N
if __name__=='__main__':
    for nm in sys.argv[1:]:
        N=net(parse(nm)); P=N.P
        T=collections.Counter(len(c) for c in N.chains); flows=set(N.fb)
        kind=[]
        for c in N.chains:
            fin=[j for j in N.head if N.head[j] in c and j in flows]; fout=[j for j in N.tail if N.tail[j] in c and j in flows]
            sup=[P.cl[N.bal[i]] for i in c]; invj=[j for j in N.tail if N.tail[j] in c and j not in flows]
            k='S' if not fin else 'D' if not fout else 'B'
            ub=sorted({(P.lb[j],P.ub[j]) for j in invj})
            kind.append((k,len(fin),len(fout),sup if any(sup) else 0,ub))
        nq=len(N.qual)/sum(len(c) for c,k in zip(N.chains,kind) if k[0]=='B')
        assert all(N.time[N.tail[j]]==N.time[N.head[j]] for j in flows)
        print(nm,'T',dict(T),'S',sum(k[0]=='S' for k in kind),'B',sum(k[0]=='B' for k in kind),'D',sum(k[0]=='D' for k in kind),'qualities',nq,'arcs',len(flows),'minflow',set(v for b,v in N.lo.values()),'cap',set(v for b,v in N.up.values()),'excl',len(N.ex))
        if len(sys.argv)<4:
            for k in kind: print('  ',k)
