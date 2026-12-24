# recorded: graphpart_clique-70
cd . && cat > clique.py <<'EOF'
"""graphpart_clique-N: weights |i-j|, 3 parts.  sum over same-part pairs (j-i) = sum over cuts t of sum_p n_p(t)(N_p-n_p(t)); for fixed part sizes a DP over (n1,n2) is exact."""
import sys; from show import *; from ledger import rec; from nl import *
def quad(P):
    q={}
    def go(e,m):
        o=e[0]
        if o=='+': [go(a,m) for a in e[1:]]
        elif o=='neg': go(e[1],-m)
        elif o=='*':
            c=1.;v=[]
            def f(e):
                nonlocal c
                if e[0]=='*': f(e[1]);f(e[2])
                elif e[0]=='n': c*=float(e[1])
                elif e[0]=='v': v.append(e[1])
                else: raise ValueError(e)
            f(e); assert len(v)==2; k=tuple(sorted(v)); q[k]=q.get(k,0)+m*c
        else: raise ValueError(e)
    go(P.obj,1); return q
for nm in sys.argv[1:]:
    P=read(nm); N=P.n//3; q=quad(P); assert not any(P.g.values()) and len(q)==3*N*(N-1)//2 and all(a%3==b%3 and c==abs(a//3-b//3) for (a,b),c in q.items()); assert P.m==N and all({j for j,c in P.J[k].items() if c}=={3*k,3*k+1,3*k+2} and P.cl[k]==P.cu[k]==1 for k in range(N))
    best=(10**9,)
    for a in range(N//3+1,N+1):
        for b in range((N-a+1)//2,min(a,N-a)+1):
            if False: pass
            c=N-a-b
            if c>b: continue
            D={(0,0):(0,None)}; H=[D]
            for t in range(N):
                E={}
                for (x,y),(v,_) in D.items():
                    z=t-x-y
                    for p,(X,Y,Z) in enumerate(((x+1,y,z),(x,y+1,z),(x,y,z+1))):
                        if X<=a and Y<=b and Z<=c:
                            w=v+X*(a-X)+Y*(b-Y)+Z*(c-Z)
                            if (X,Y) not in E or w<E[X,Y][0]: E[X,Y]=(w,p)
                D=E; H.append(D)
            v=D[a,b][0]
            if v<best[0]:
                s=(a,b); L=[]
                for t in range(N,0,-1): p=H[t][s][1]; L.append(p); s=(s[0]-(p==0),s[1]-(p==1))
                best=(v,(a,b,c),L[::-1])
    if N%3==0: # equal thirds are included only if a>=N//3
        pass
    x=[0.]*P.n
    for i,p in enumerate(best[2]): x[3*i+p]=1.
    print(nm,'optimum',best[:2],'model value',objective(P,x),'viol',violation(P,x)); assert objective(P,x)==best[0]; r=rec(nm,float(best[0]),'exact','weights are |i-j|: dynamic program over part counts for every choice of part sizes',x=x,optimal=True); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','closed')})
EOF
sed -i '' 's/for a in range(N\/\/3+1,N+1):/for a in range((N+2)\/\/3,N+1):/' clique.py
.venv/bin/python clique.py graphpart_clique-70 2>&1 | tail -3 | cut -c1-300
cat > srflp.py <<'EOF'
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
    P=read(nm); Q=[k for k in range(P.m) if P.con[k] and P.con[k]!=('n','0')]; assert len(Q)==1; k=Q[0]; q,L,K=poly(P.con[k]); N=P.n-1; n=next(n for n in range(3,99) if n*(n-1)//2==N); idx={}; t=0
    for i in range(n):
        for j in range(i+1,n): idx[i,j]=t; t+=1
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
    def model(p):          # p: order
        pos={v:i for i,v in enumerate(p)}; x={idx[i,j]:int(pos[i]<pos[j]) for i,j in idx}; q_,L_,K_=poly(P.con[k]); return Fr(P.cl[k])-K_-sum(b*x[a] for a,b in L_.items())-sum(b*x[a[0]]*x[a[1]] for a,b in q_.items())-sum(Fr(b)*x[a] for a,b in P.J[k].items() if a!=z and b),x
    def dp(p):
        s=Fr(0)
        for a in range(n):
            for b in range(a+1,n): i,j=sorted((p[a],p[b])); s+=c[i,j]*sum(l2[p[t]] for t in range(a+1,b))
        return s
    ps=[random.sample(range(n),n) for _ in range(12)]; K0={model(p)[0]-dp(p) for p in ps}; assert len(K0)==1; K0=K0.pop(); D=1
    for v in c.values(): D=D*v.denominator//gcd(D,v.denominator)
    return P,n,l2,{a:int(v*D) for a,v in c.items()},D,K0,model,z
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,n,l,c,D,K0,model,z=load(nm); print(nm,'n',n,'lengths',l,'flow max',max(c.values()),'scale',D,'const',K0,'half-length identity',K0==sum(Fr(v,D)*Fr(l[i]+l[j],2) for (i,j),v in c.items()))
        with open('runs/%s.dat'%nm,'w') as f: f.write('%d\n%s\n'%(n,' '.join(map(str,l)))); [f.write(' '.join(str(c.get((min(i,j),max(i,j)),0)) for j in range(n))+'\n') for i in range(n)]
        for d in readsol(nm).values():
            x=solx(P,d); pos=[sum(1 for j in range(n) if j!=i and ((x[[0,1][0] if 0 else 0] if 0 else 0) or (x[(lambda i,j:i*n-i*(i+1)//2+j-i-1)(min(i,j),max(i,j))]>.5)==(j<i))) for i in range(n)]; p=sorted(range(n),key=lambda i:pos[i]); print('  listed z',x[z],'my value of its order',float(model(p)[0]),'dp target',(model(p)[0]-K0)*D)
EOF
.venv/bin/python srflp.py faclay30 faclay30h faclay33 faclay35 2>&1 | cut -c1-330
