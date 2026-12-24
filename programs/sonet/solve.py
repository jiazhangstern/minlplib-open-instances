import sys; sys.path.insert(0,'.')
from nl import *
from fractions import Fraction as Fr
import subprocess, random
def tri(n):   # pair -> var index, ordered (0,1),(0,2),...
    c={};k=0
    for i in range(n):
        for j in range(i+1,n): c[i,j]=k;k+=1
    return c
def parse_A(P):  # x_ij = 1 iff i,j in different blocks
    n=round((1+(1+8*P.n)**.5)/2)
    T=[k for k in range(P.m) if P.con[k] is None or not poly(P.con[k],P)]; Ts=set(T); Q=[k for k in range(P.m) if k not in Ts]
    inc=[{v for t in full_poly(P,k) for v in t} for k in Q]; assert len(inc)==n and all(len(q)==n-1 for q in inc)
    X={}
    for i in range(n):
        for j in range(i+1,n): v,=inc[i]&inc[j]; X[i,j]=v
    inv={v:k for k,v in X.items()}; assert len(inv)==P.n
    # triangle constraints: x_ik <= x_ij + x_jk, all of them present
    S=set()
    for k in T:
        assert P.cu[k]==0 and P.cl[k]==-math.inf; J=P.J[k]; a=[v for v,c in J.items() if c==1]; b=[v for v,c in J.items() if c==-1]; assert len(a)==1 and len(b)==2 and len(J)==3
        s=[set(inv[v]) for v in a+b]; assert s[1]^s[2]==s[0]; S.add((a[0],frozenset(b)))
    assert len(S)==3*(n*(n-1)*(n-2)//6)
    d=[[None]*n for _ in range(n)]; rhs=set()
    assert len(Q)==n; cen=[]
    for k in Q:
        p=full_poly(P,k); assert all(len(t)==2 for t in p); rhs.add(P.cl[k]); assert P.cu[k]==math.inf
        cnt=[0]*n
        ends=None
        for (a,b),c in p.items():
            com=set(inv[a])&set(inv[b]); ends=com if ends is None else ends&com
        i,=ends; cen.append(i)
        for (a,b),c in p.items():
            u,=set(inv[a])-{i}; v,=set(inv[b])-{i}; assert d[u][v] in (None,c); d[u][v]=d[v][u]=c
    assert sorted(cen)==list(range(n)) and len(rhs)==1
    d=[[x or 0 for x in r] for r in d]; obj=full_poly(P); assert all(len(t)==1 for t in obj)
    p=[[0]*n for _ in range(n)]
    for (t,),c in obj.items(): i,j=inv[t]; p[i][j]=p[j][i]=c
    # node i constraint: sum over pairs both outside block(i) of d >= rhs  <=>  load(block) <= total - rhs
    tot=sum(Fr(str(d[i][j])) for i in range(n) for j in range(i)); cap=tot-Fr(str(rhs.pop())); base=sum(Fr(str(p[i][j])) for i in range(n) for j in range(i))
    def x(part):
        b={i:k for k,B in enumerate(part) for i in B}; return [float(b[inv[v][0]]!=b[inv[v][1]]) for v in range(P.n)]
    return n,d,p,cap,base,-1,x       # objective = base - inside

def parse_B(P):  # ring i = representative i (y_0 = 1 implicit) plus members j>i
    n=next(q for q in range(3,60) if q*(q-1)//2+q-1==P.n+1)
    X={};Y={};v=0
    for i in range(n-1):
        if i: Y[i]=v; v+=1
        for j in range(i+1,n): X[i,j]=v; v+=1
    Y[n-1]=v; v+=1
    return n,X,Y,v
def F(c): return Fr(str(c))
def K(*a): return tuple(sorted(a))
def parse_B2(P):
    n=next(q for q in range(3,60) if q*(q-1)//2+q-1==P.n)
    Q=[];links=set();eqs=[]
    for k in range(P.m):
        p=full_poly(P,k)
        if any(len(t)==2 for t in p): Q.append((k,p)); continue
        J={j:c for j,c in P.J[k].items() if c}
        if P.cl[k]==P.cu[k]: assert P.cl[k]==1 and set(J.values())=={1.0}; eqs.append(frozenset(J))
        else: a,=[j for j,c in J.items() if c==1]; b,=[j for j,c in J.items() if c==-1]; assert P.cu[k]==0; links.add((a,b))
    E={len(e)-1:e for e in eqs}; assert sorted(E)==list(range(1,n)) and len(eqs)==n-1
    lk=dict(links); assert len(lk)==len(links); tg=set(lk.values()); X={};Y={}
    for j in range(1,n):
        y=[v for v in E[j] if v in tg]
        if j==n-1 and not y: y=[v for v in E[j] if v not in lk and not any(v in t for t in Q[0][1])]
        Y[j]=y[0]; assert len(y)==1
    Yi={v:i for i,v in Y.items()}
    for j in range(1,n):
        for v in E[j]:
            if v==Y[j]: continue
            i=Yi[lk[v]] if v in lk else 0; assert (i,j) not in X; X[i,j]=v
    assert set(X)=={(i,j) for i in range(n) for j in range(i+1,n)} and len(set(X.values())|set(Y.values()))==P.n
    ring={}
    for k,q in Q:
        r={i for i in range(n-1) if any(t[0] in {X[i,j] for j in range(i+1,n)} for t in q if len(t)==1)}; assert len(r)==1; ring[r.pop()]=(k,q)
    assert sorted(ring)==list(range(n-1)); Q=[ring[i] for i in range(n-1)]
    q0=Q[0][1]; q1=Q[1][1]; d=[[Fr(0)]*n for _ in range(n)]
    for j in range(1,n):
        for l in range(j+1,n): d[j][l]=d[l][j]=-F(q0.get(K(X[0,j],X[0,l]),0))
    D=[None]*n
    for j in range(2,n): D[j]=F(q1[(X[1,j],)])
    for j in range(2,n): d[0][j]=d[j][0]=D[j]-sum(d[j][1:])
    d[0][1]=d[1][0]=Fr(0)
    # ring 0 linear coefficient of x_01 is D_1-d_01=sum_{k>=2} d_1k; cap from rings >=2, then D_1 from ring 1
    caps={-F(Q[i][1][(Y[i],)])+D[i] for i in range(2,n-1)}; assert len(caps)==1,caps; cap=caps.pop()
    D[1]=cap+F(q1[(Y[1],)]); d[0][1]=d[1][0]=D[1]-sum(d[1][2:]); D[0]=sum(d[0])
    assert cap-D[0]==F(P.cu[0]) and all(D[i]==sum(d[i]) for i in range(n)) and all(x>=0 for r in d for x in r) and D[n-1]<=cap
    for i,(k,q) in enumerate(Q):       # full symbolic check of every capacity constraint
        e={}
        if i: e[(Y[i],)]=-(cap-D[i]); assert P.cu[k]==0
        for j in range(i+1,n):
            e[(X[i,j],)]=D[j]-(d[i][j] if i==0 else 0)
            if i and d[i][j]: e[K(Y[i],X[i,j])]=-d[i][j]
            for l in range(j+1,n):
                if d[j][l]: e[K(X[i,j],X[i,l])]=-d[j][l]
        assert {t:F(c) for t,c in q.items()}=={t:c for t,c in e.items() if c} and P.cl[k]==-math.inf
    ob={t:F(c) for t,c in full_poly(P).items()}; p=[[Fr(0)]*n for _ in range(n)]
    for j in range(1,n):
        p[0][j]=p[j][0]=-ob.get((X[0,j],),0)
        for l in range(j+1,n): p[j][l]=p[l][j]=-ob.get(K(X[0,j],X[0,l]),0)
    e={}
    for i in range(n):
        for j in range(i+1,n):
            if p[i][j]: e[(X[0,j],) if i==0 else K(Y[i],X[i,j])]=-p[i][j]
            for l in range(j+1,n):
                if p[j][l]: e[K(X[i,j],X[i,l])]=-p[j][l]
    assert ob==e, 'objective mismatch'
    def x(part):
        z=[0.0]*P.n
        for B in part:
            r=min(B); 
            if r: z[Y[r]]=1.0
            for j in B:
                if j>r: z[X[r,j]]=1.0
        return z
    return n,d,p,cap,Fr(0),-1,x
def run(nm):
    P=read(nm); assert P.sense=='min' and len(P.int)==P.n
    n,d,p,cap,base,sg,x=(parse_A if P.m>1000 else parse_B2)(P)
    d=[[Fr(str(c)) if not isinstance(c,Fr) else c for c in r] for r in d]; p=[[Fr(str(c)) if not isinstance(c,Fr) else c for c in r] for r in p]
    L=math.lcm(*[c.denominator for r in d+p for c in r],cap.denominator)
    f=f'{ROOT}/sonet/{nm}.txt'; open(f,'w').write(f'{n} {int(cap*L)}\n'+'\n'.join(' '.join(str(int(c*L)) for c in r) for r in d+p)+'\n')
    out=subprocess.run([ROOT+'/sonet/part',f],capture_output=True,text=True).stdout.split('\n')
    best=Fr(int(out[0].split()[-1]),L); val=base-best; part=[list(map(int,b.split())) for b in out[1].split('|') if b.strip()]
    z=x(part); t=table().set_index('name')
    print(nm,'n',n,out[0],'OPT',float(val),'model objective',objective(P,z),'viol',violation(P,z),'| listed dual',t.dualbound[nm],'primal',t.primalbound[nm],'blocks',part,flush=True)
if __name__=='__main__':
    for nm in sys.argv[1:]: run(nm)
