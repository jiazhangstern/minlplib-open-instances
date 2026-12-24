# recorded: synheat
cd . && sed -i '' '72s/x\[I\]=np.round(X\[I\])/I=list(P.int); x[I]=np.round(np.array(X,dtype=float)[I])/' mcbb.py && cat > hx.py <<'EOF'
"""heat exchanger networks: cost a*q/D(dt).  U>=D concave => q^2/U and 1/U convex; on q in [ql,qu]: q >= (q^2+ql*qu)/(ql+qu), so a*q/D >= a*(p+ql*qu*r)/(ql+qu), p>=q^2/U, r>=1/U.
   Branch only on q (and on/off).  Node bounds recomputed from LP multipliers over the variable box."""
import sys,re,time,heapq; from nl import *; from show import s; from ledger import rec; import numpy as np, highspy, scipy.sparse as sp
nm=sys.argv[1]; TL=float(sys.argv[2]); rel=float(sys.argv[3]) if len(sys.argv)>3 else 8e-5
P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); inc=objective(P,X); st=s(P.obj); num=r'([\d.e+-]+)'
T=[]
for m in re.finditer(r'\(\(2\*x(\d+)\)/\(\(\(\(\(\(\.5\*x(\d+)\)\*x(\d+)\)\*\(x(\d+) \+ x(\d+)\)\) \+ 1e-6\)\^\.33333\) \+ 1e-6\)\)',st): q,a,b,a2,b2=map(int,m.groups()); assert (a,b)==(a2,b2); T.append((300.,q,a,b,None,1e-6))
for m in re.finditer(r'\(\(%s\*x(\d+)\)/\(\(\(\(%s\*x(\d+)\)\*\(%s \+ (?:\(\.5\*)?x(\d+)\)?\)\) \+ 1e-6\)\^\.33333\)\)'%(num,num,num),st):
    c,q,k,a,k2,a2=m.groups(); C=2*float(k) if m.group(0).count('(.5*') else float(k2); T.append((150*float(c),int(q),int(a),None,C,0.)); assert a==a2
assert len(T)==12,(len(T),T)
def hh(a,b): return (.5*a*b*(a+b))**(1/3)
def U(a,b): return hh(a,b)**.99999*(1+3.4e-10)+1e-6
def dU(a,b): h=hh(a,b); f=.99999*h**(-.00001)*(1+3.4e-10)*h/3; return f*(1/a+1/(a+b)),f*(1/b+1/(a+b))
def D(t,x): a=x[t[2]]; b=x[t[3]] if t[3] is not None else t[4]; return (.5*a*b*(a+b)+1e-6)**.33333+t[5]
def true(t,x): return t[0]*x[t[1]]/D(t,x)
rng=np.random.default_rng(0); n=P.n
def resid(x): return objective(P,x)-sum(true(t,x) for t in T)
base=np.full(n,10.); r0=resid(base); lin=np.array([resid(base+np.eye(n)[j])-r0 for j in range(n)]); c0=r0-lin@base
for _ in range(50): x=rng.uniform(10,300,n); assert abs(resid(x)-lin@x-c0)<1e-6*abs(resid(x)),(resid(x),lin@x+c0)
for _ in range(2000):
    a,b=rng.uniform(10,300,2); assert (.5*a*b*(a+b)+1e-6)**.33333+1e-6<=U(a,b)*(1+1e-13)
# bounds
rows=[({j:c for j,c in P.J[k].items() if c},P.cl[k],P.cu[k]) for k in range(P.m)]; assert all(not P.con[k] or P.con[k][0]=='n' for k in range(P.m))
lb=np.array(P.lb,float); ub=np.array(P.ub,float)
for _ in range(60):
    for r,l,u in rows:
        lo=sum(c*(lb[j] if c>0 else ub[j]) for j,c in r.items()); hi=sum(c*(ub[j] if c>0 else lb[j]) for j,c in r.items())
        for j,c in r.items():
            lo2=sum(d*(lb[i] if d>0 else ub[i]) for i,d in r.items() if i!=j); hi2=sum(d*(ub[i] if d>0 else lb[i]) for i,d in r.items() if i!=j)
            for bnd,isup in (((u-lo2)/c,c>0),((l-hi2)/c,c<0)):
                if np.isfinite(bnd):
                    if isup: ub[j]=min(ub[j],bnd+1e-9*(1+abs(bnd)))
                    else: lb[j]=max(lb[j],bnd-1e-9*(1+abs(bnd)))
for j in range(n):
    if not np.isfinite(ub[j]): assert lin[j]>=0,(j,lin[j]); ub[j]=1e4+(inc+1)/max(lin[j],1e-9) if lin[j]>0 else 1e6
lb=np.maximum(lb,np.array(P.lb,float))
zof={}
for r,l,u in rows:
    if len(r)==2 and u==0 and l==-np.inf:
        (j,cj),(k,ck)=r.items(); 
        if k in P.int and cj==1: zof[j]=k
        if j in P.int and ck==1: zof[k]=j
Q=[t[1] for t in T]; Zv=[zof[q] for q in Q]; NT=len(T); print(nm,'inc',inc,'viol',violation(P,X),'q',[round(X[q],1) for q in Q],'z',[int(round(X[z])) for z in Zv],'qub',[round(ub[q]) for q in Q],flush=True)
# LP: x, p_t, r_t, c_t
N=n+3*NT; pI=lambda t:n+t; rI=lambda t:n+NT+t; cI=lambda t:n+2*NT+t
L=np.r_[lb,np.zeros(3*NT)]; UU=np.r_[ub,[ub[q]**2/9.9 for q in Q],np.full(NT,.2),[t[0]*ub[t[1]]/9.9 for t in T]]; cost=np.r_[lin,np.zeros(2*NT),np.ones(NT)]
R=[(dict(r),l,u) for r,l,u in rows]; crow=[]
for t in range(NT): crow.append(len(R)); R.append(({cI(t):1.,pI(t):-T[t][0]/ub[Q[t]],rI(t):0.},0.,np.inf))
H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); inf=highspy.kHighsInf
for j in range(N): H.addVar(L[j],UU[j]); H.changeColCost(j,cost[j])
ROW=[];
def addrow(r,l,u): k=list(r); H.addRow(l if np.isfinite(l) else -inf,u if np.isfinite(u) else inf,len(k),np.array(k,dtype=np.int32),np.array([r[j] for j in k],float)); ROW.append((np.array(k),np.array([r[j] for j in k],float),l,u))
for r in R: addrow(*r)
def cut(t,q,a,b):
    a_,qv,i1,i2,C,_=T[t]; u=U(a,b); g1,g2=dU(a,b)
    # p >= q0^2/u + 2q0/u (q-q0) - q0^2/u^2 (g1 da + g2 db);  r >= 1/u - (g1 da+g2 db)/u^2
    k=q*q/u/u; row={pI(t):1.,qv:-2*q/u,i1:k*g1}; rhs=q*q/u-2*q*q/u+k*g1*a+(k*g2*b if i2 is not None else 0); 
    if i2 is not None: row[i2]=k*g2
    if q>0: addrow(row,rhs-1e-9*(1+abs(rhs)),np.inf)
    k=1/u/u; row={rI(t):1.,i1:k*g1}; rhs=1/u+k*g1*a+(k*g2*b if i2 is not None else 0)
    if i2 is not None: row[i2]=k*g2
    addrow(row,rhs-1e-12,np.inf)
for t in range(NT):                                         # soundness of the cuts on random points
    _,q_,i1,i2,C,_=T[t]
    for _ in range(100):
        q0,a0,b0,q1,a1,b1=rng.uniform(1,3000),*rng.uniform(10,300,2),rng.uniform(0,3000),*rng.uniform(10,300,2)
        if i2 is None: b0=b1=C
        u=U(a0,b0); g1,g2=dU(a0,b0); da,db=a1-a0,b1-b0; assert q1*q1/U(a1,b1)>=q0*q0/u+2*q0/u*(q1-q0)-q0*q0/u/u*(g1*da+g2*db)-1e-9*(1+q1*q1); assert 1/U(a1,b1)>=1/u-(g1*da+g2*db)/u/u-1e-13
    for q in np.linspace(ub[q_]/8,ub[q_],4):
        for a in (10,30,90,250):
            for b in ((10,30,90,250) if i2 is not None else (C,)): cut(t,q,a,b)
def setnode(nd):
    for t in range(NT):
        s_,ql,qu=nd[t]; q,z=Q[t],Zv[t]
        if s_==0: H.changeColBounds(z,0,0); H.changeColBounds(q,0,0); w=(0.,0.)
        else: H.changeColBounds(z,1. if s_==1 else 0.,1.); H.changeColBounds(q,ql,qu); w=(-T[t][0]/(ql+qu),-T[t][0]*ql*qu/(ql+qu))
        H.changeCoeff(crow[t],pI(t),w[0]); H.changeCoeff(crow[t],rI(t),w[1]); k,v,_,_=ROW[crow[t]]; v[1],v[2]=w
def nodebounds(nd):
    l,u=L.copy(),UU.copy()
    for t in range(NT):
        s_,ql,qu=nd[t]; l[Q[t]],u[Q[t]]=ql,qu; l[Zv[t]],u[Zv[t]]=(0,0) if s_==0 else ((1,1) if s_==1 else (0,1))
    return l,u
def safe(nd,dual):                                            # weak duality in floating point with recomputed reduced costs
    d=cost.copy(); v=c0
    for y,(k,a,l,u) in zip(dual,ROW):
        if y==0 or (y>0 and l==-np.inf) or (y<0 and u==np.inf): continue
        v+=y*(l if y>0 else u); d[k]-=y*a
    l,u=nodebounds(nd); return v+np.minimum(d*l,d*u).sum()
def solve(nd,cutoff,rounds=12):
    setnode(nd); last=-1e99
    for it in range(rounds):
        H.run(); ms=H.getModelStatus()
        if ms==highspy.HighsModelStatus.kInfeasible:
            return 'inf',None
        assert ms==highspy.HighsModelStatus.kOptimal,ms
        so=H.getSolution(); x=np.array(so.col_value); v=H.getInfo().objective_function_value+c0
        if v>cutoff+1e-3: 
            b=safe(nd,so.row_dual)
            if b>cutoff: return b,None
        add=0
        for t in range(NT):
            if nd[t][0]==0: continue
            a=max(x[T[t][2]],10.); b=max(x[T[t][3]],10.) if T[t][3] is not None else T[t][4]; q=x[Q[t]]; u=U(a,b); w=ROW[crow[t]][1]
            if (q*q/u-x[pI(t)])*-w[1]+(1/u-x[rI(t)])*-w[2]>.2: cut(t,q,a,b); add+=1
        if not add or v-last<.3 and it>3: break
        last=v
    return safe(nd,so.row_dual),x
t0=time.time(); thr=inc*(1-rel); root=[(2,0.,ub[q]) for q in Q]; v,x=solve(root,thr,40); print('root bound',v,'cuts',len(ROW)-len(R),flush=True)
heap=[(v,0,root,x)]; cnt=0; pr=[]; inf_=0; rp=0; best=inc
while heap and time.time()-t0<TL:
    v,_,nd,x=heapq.heappop(heap)
    if time.time()-rp>20: rp=time.time(); print('  bound %.4f open %d nodes %d infeas %d rows %d gap %.2e %.0fs'%(v,len(heap)+1,cnt,inf_,len(ROW),(inc-v)/inc,time.time()-t0),flush=True)
    gaps=[(true(T[t],x)-x[cI(t)]+(5500*(1-x[Zv[t]]) if nd[t][0]==2 else 0)) if nd[t][0] else -1 for t in range(NT)]; t=int(np.argmax(gaps)); s_,ql,qu=nd[t]; q=x[Q[t]]
    if s_==2: ch=[(0,0.,0.),(1,0.,qu)]
    else:
        m=.7*q+.3*.5*(ql+qu); 
        if qu-ql<1e-6: print('interval exhausted',nd,gaps); break
        ch=[(1,ql,m),(1,m,qu)]
    for c in ch:
        n2=list(nd); n2[t]=c; b,x2=solve(n2,thr); cnt+=1
        if b=='inf': inf_+=1
        elif x2 is None: pr.append(b)
        elif b>=thr: pr.append(b)
        else: heapq.heappush(heap,(max(b,v),cnt,n2,x2))
lo=min([h[0] for h in heap]+pr+[inc]); print('final bound %.6f listed %.6f nodes %d infeasible %d open %d %.0fs'%(lo,inc,cnt,inf_,len(heap),time.time()-t0))
if '--dry' not in sys.argv: r=rec(nm,float(lo),'numeric','branch and bound on heat loads only: q^2/LMTD and 1/LMTD are convex, chord in q (%d nodes, bounds recomputed from LP multipliers, %d nodes discarded on HiGHS infeasibility)'%(cnt,inf_),x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
perl -e 'alarm 115; exec @ARGV' .venv/bin/python hx.py synheat 80 2>&1 | tail -15 | cut -c1-330
