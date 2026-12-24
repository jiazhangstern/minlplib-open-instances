"""faclay*: single-row facility layout. Recover flows c and lengths l from the model's quadratic row, check the reconstruction exactly on random permutations and on the listed solution, write the DP input."""
import sys,itertools,random; from nl import *; from fractions import Fraction as Fr; from math import gcd
def poly(e):
    q={};L={};K=[Fr(0)]
    def go(e,m):
        o=e[0]
        if o=='+': [go(a,m) for a in e[1:]]
        elif o=='-': go(e[1],m); go(e[2],-m)
        elif o=='neg': go(e[1],-m)
        elif o=='n': K[0]+=m*Fr(e[1])
        else:
            c=Fr(1);v=[]
            def f(e):
                nonlocal c
                if e[0]=='*': f(e[1]);f(e[2])
                elif e[0]=='n': c*=Fr(e[1])
                elif e[0]=='v': v.append(e[1])
                elif e[0]=='neg': c=-c; f(e[1])
                else: raise ValueError(e[0])
            f(e); k=tuple(sorted(v))
            if len(k)==2: q[k]=q.get(k,0)+m*c
            else: L[k[0]]=L.get(k[0],0)+m*c
    go(e,1); return q,L,K[0]
def load(nm):
    P=read(nm); Q=[k for k in range(P.m) if P.con[k] and P.con[k]!=('n','0')]; assert len(Q)==1; k=ROW=Q[0]; q,L,K=poly(P.con[k]); N=P.n-1; n=next(n for n in range(3,99) if n*(n-1)//2==N); idx={}; t=0
    tri=[]                                   # pair labels from the triangle rows 0<=x_ij-x_ik+x_jk<=1, triples in lexicographic order
    for r in range(P.m):
        if r!=k: nz={a:c for a,c in P.J[r].items() if c}; assert len(nz)==3; sg_=1 if sum(nz.values())>0 else -1; ng=[a for a,c in nz.items() if c*sg_<0]; assert len(ng)==1; tri.append((ng[0],frozenset(a for a in nz if a!=ng[0])))
    uniq=list(dict.fromkeys(tri)); T3=list(itertools.combinations(range(n),3)); assert len(uniq)==len(T3)
    for (i,j,l_),(a,b) in zip(T3,uniq): assert idx.setdefault((i,l_),a)==a
    for (i,j,l_),(a,b) in zip(T3,uniq):
        if j==i+1 and l_>=i+3: q0=set(b)-{idx[j,l_]}; assert len(q0)==1; q0=q0.pop(); assert idx.setdefault((i,j),q0)==q0
        if l_==j+1 and j>=i+2: q0=set(b)-{idx[i,j]}; assert len(q0)==1; q0=q0.pop(); assert idx.setdefault((j,l_),q0)==q0
    assert len(idx)==N and len(set(idx.values()))==N and all(b=={idx[i,j],idx[j,l_]} for (i,j,l_),(a,b) in zip(T3,uniq))
    z=N; assert P.J[k].get(z) in (1.0,-1.0) or print('obj coef',P.J[k].get(z)); sg=int(P.J[k][z]); 
    for j,c in P.J[k].items():
        if c and j!=z: L[j]=L.get(j,0)+Fr(c)
    # row: cl <= quad + sg*z <= cu ; z>= ...
    assert sg==1 and np.isfinite(P.cl[k]) and P.g=={z:1.0} or {a:b for a,b in P.g.items() if b}=={z:1.0}; q={a:-b for a,b in q.items()}; L={a:-b for a,b in L.items()}; K=Fr(P.cl[k])-K      # z >= K+L+q
    W={}
    for a in range(n):
        for b in range(a+1,n):
            for c in range(b+1,n):
                g=lambda u,v:q.pop(tuple(sorted((idx[u],idx[v]))),Fr(0))
                W[a,b,c]=-g((a,c),(b,c))/2; W[a,c,b]=g((a,b),(b,c))/2; W[b,c,a]=-g((a,b),(a,c))/2
    assert not q and all(v>=0 for v in W.values())
    # factor W[i,j,k]=c_ij l_k
    l=[None]*n; l[0]=Fr(1); ch=True
    pr=[(i,j) for i in range(n) for j in range(i+1,n)]
    while None in l and ch:
        ch=False
        for i,j in pr:
            ks=[k for k in range(n) if k not in (i,j) and W[i,j,k]]; kn=[k for k in ks if l[k] is not None]
            if kn:
                c=W[i,j,kn[0]]/l[kn[0]]
                for k in ks:
                    if l[k] is None: l[k]=W[i,j,k]/c; ch=True
    c={}
    for i,j in pr:
        r={W[i,j,k]/l[k] for k in range(n) if k not in (i,j)}; assert len(r)==1,(i,j,r); c[i,j]=r.pop()
    m=1
    for v in l: m=m*v.denominator//gcd(m,v.denominator)
    l2=[int(v*m) for v in l]; g=0
    for v in l2: g=gcd(g,v)
    l2=[v//g for v in l2]; f=l[0]/l2[0]; c={k:v*f for k,v in c.items()}
    # z = K0 + sum c_ij * between lengths, K0 = constant
    qq,LL,KK=poly(P.con[ROW]); lin={a:Fr(b) for a,b in P.J[ROW].items() if a!=z and b}
    def model(p):          # p: order; the row gives  z >= cl - row(x)
        pos={v:i for i,v in enumerate(p)}; x={idx[i,j]:int(pos[i]<pos[j]) for i,j in idx}; return Fr(P.cl[ROW])-KK-sum(b*x[a] for a,b in LL.items())-sum(b*x[a[0]]*x[a[1]] for a,b in qq.items())-sum(b*x[a] for a,b in lin.items()),x
    def dp(p):
        s=Fr(0)
        for a in range(n):
            for b in range(a+1,n): i,j=sorted((p[a],p[b])); s+=c[i,j]*sum(l2[p[t]] for t in range(a+1,b))
        return s
    ps=[random.sample(range(n),n) for _ in range(12)]; K0={model(p)[0]-dp(p) for p in ps}; assert len(K0)==1; K0=K0.pop(); D=1
    for v in c.values(): D=D*v.denominator//gcd(D,v.denominator)
    P.pairidx=idx; return P,n,l2,{a:int(v*D) for a,v in c.items()},D,K0,model,z
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,n,l,c,D,K0,model,z=load(nm); print(nm,'n',n,'lengths',l,'flow max',max(c.values()),'scale',D,'const',K0,'half-length identity',K0==sum(Fr(v,D)*Fr(l[i]+l[j],2) for (i,j),v in c.items()))
        with open('runs/%s.dat'%nm,'w') as f: f.write('%d\n%s\n'%(n,' '.join(map(str,l)))); [f.write(' '.join(str(c.get((min(i,j),max(i,j)),0)) for j in range(n))+'\n') for i in range(n)]
        ix=lambda i,j:P.pairidx[i,j]
        for d in readsol(nm).values():
            x=solx(P,d); bef=lambda i,j:(x[ix(i,j)]>.5) if i<j else (x[ix(j,i)]<.5); p=sorted(range(n),key=lambda i:sum(bef(j,i) for j in range(n) if j!=i)); print('  listed z',x[z],'exact value of its order',float(model(p)[0]),'DP target',(model(p)[0]-K0)*D,'order',p)
