"""local pockets of grid models: keep only the constraints near chosen buses (dropping rows is always a relaxation)."""
from pf2 import *; import collections,copy
def index(P,K):
    """owner of every lifted variable: a line (a,b) or a bus"""
    K.own={}; 
    for b,w in K.bus.items(): K.own[w]=('b',b)
    for ab,(r,q) in K.W.items(): K.own[r]=K.own[q]=('l',ab)
    for z,(ab,on,off) in K.sw.items():
        K.own[z]=('l',ab)
        for v in on+off: K.own[v]=('l',ab)
    side={}
    for z,(ab,on,off) in K.sw.items(): side[on[0]]=ab[0]; side[on[1]]=ab[1]
    for b,w in K.bus.items(): side[w]=b
    K.fb={}; fl=[]; K.pair={}
    for l,a,z in K.L:
        lin=[v for v in l if v not in K.own]; ow={K.own[v] for v in l if v in K.own}; ln={o[1] for o in ow if o[0]=='l'}
        if len(lin)==1 and a==z and len(ln)==1:
            f=lin[0]; ab=next(iter(ln)); K.pair.setdefault(f,ab); bs={side[v] for v in l if v in side}; fl.append(f)
            if len(bs)==1: K.fb[f]=next(iter(bs))
    for f in fl: K.own[f]=('l',K.pair[f])
    K.balrow={}; todo=[]
    for i,(l,a,z) in enumerate(K.L):
        if a==z and any(v in K.pair for v in l) and not any(v in K.own and v not in K.pair for v in l): todo.append(i)
    for i in todo:
        l=K.L[i][0]; fs=[v for v in l if v in K.pair]; c=set.intersection(*[set(K.pair[f]) for f in fs]); g={K.fb[f] for f in fs if f in K.fb}; assert len(g)<=1,g
        if g: K.balrow[i]=next(iter(g)); assert K.balrow[i] in c
        elif len(c)==1: K.balrow[i]=next(iter(c))
    K.bal=todo; return K
def sub(K,S):
    S=set(S); k=copy.copy(K); keep=lambda o: (o[1] in S) if False else True
    line=lambda ab: ab[0] in S or ab[1] in S; k.L=[]; bal=set(K.bal)
    for i,(l,a,z) in enumerate(K.L):
        if i in bal:
            if K.balrow.get(i) in S: k.L.append((l,a,z))
            continue
        o=[K.own.get(v) for v in l]
        if None in o: 
            if all(x is None or line(x[1]) if x is None or x[0]=='l' else True for x in o) and any(x is not None for x in o): k.L.append((l,a,z))
            continue
        ls=[x[1] for x in o if x[0]=='l']
        if ls and all(line(x) for x in ls): k.L.append((l,a,z))
    k.W={ab:rq for ab,rq in K.W.items() if line(ab)}; k.edges=[ab for ab in K.edges if line(ab)]; T=S|{b for ab in k.edges for b in ab}; k.bus={b:w for b,w in K.bus.items() if b in T}
    k.disc=[d for d in K.disc if all(v in K.own and line(K.own[v][1]) for v in d[0])]; k.cones=[c for c in K.cones if all(line(K.own[v][1]) for v in c[0])]; k.sw={z:s for z,s in K.sw.items() if line(s[0])}
    k.lo=list(K.lo); k.hi=list(K.hi); k.psd=[]; k.sub=S; return k
def close(k):
    """drop unused variables"""
    used={v for l,_,_ in k.L for v in l}|{v for vs,_ in k.disc for v in vs}|{x for vs,i,j in k.cones for x in list(vs)+[i,j]}|{v for d,M in k.psd for v,_ in M.values()}; k.volt=set(range(k.n))-used; return k
def feas(k,fx=(),tl=300):
    q=copy.copy(k); q.lo=list(k.lo); q.hi=list(k.hi)
    for z,v in fx: q.lo[z]=q.hi[z]=float(v)
    lo,hi=tighten(q)
    if (lo>hi+1e-9).any(): lo,hi=np.array(q.lo),np.array(q.hi)
    st,val,y,lam,Zs,xs=relax2(q,lo,hi,feas=True,tl=tl); m=check2(q,lo,hi,y,lam,Zs,feas=True) if 'nfeasible' in st else None; return st,m,y
def ball(K,R,rad):
    G=nx.Graph(list(K.W)); D=set(R)
    for _ in range(rad): D|={u for b in D for u in G[b]}
    return D
if __name__=='__main__':
    nm,rows,rads,mode=sys.argv[1],sys.argv[2].split(','),list(map(int,sys.argv[3].split(','))),sys.argv[4]; P=read(nm); K=index(P,canon2(P)); print('balances',len(K.bal),'located',len(K.balrow))
    key={frozenset((j,float(c)) for j,c in P.J[k].items() if c):P.cn[k] for k in range(P.m) if (not P.con[k] or P.con[k][0]=='n') and P.cl[k]==P.cu[k]}; bus={key.get(frozenset(K.L[i][0].items())):b for i,b in K.balrow.items()}; R=[bus[r] for r in rows]; print('buses',[P.vn[b] if nm.endswith('p') and not nm.endswith('spp') or True else b for b in set(R)])
    for rad in rads:
        S=ball(K,R,rad); k=sub(K,S); mc=2
        if mode=='sdp': mc=sdp(k)
        else: soc(k)
        close(k); t=time.time(); st,m,y=feas(k); print(nm,mode,'radius',rad,'buses',len(S),'clique',mc,'switches',len(k.sw),st,'margin',m,'%.1fs'%(time.time()-t),flush=True)
        if m and m>0: break
