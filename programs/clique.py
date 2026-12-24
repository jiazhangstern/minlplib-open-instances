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
    for a in range((N+2)//3,N+1):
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
