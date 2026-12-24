"""heatexch_spec3: cost K*(c*q/D+eps)^.6.  For q in [ql,qu]: q^.6>=al+be*q (chord), q>=(q^2+ql*qu)/(ql+qu); p>=q^2/U^.6, r>=U^-.6 jointly convex.
   MILP with piecewise q-intervals (refined where the solution needs it) and gradient cuts."""
import sys,re,time; from nl import *; from show import s; from ledger import rec; import numpy as np, highspy
nm='heatexch_spec3'; TL=float(sys.argv[1]); TH=int(sys.argv[2]); P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); inc=objective(P,X); st=s(P.obj); n=P.n; T=[]
i0=st.index('(146*'); ks=[(m.start(),float(m.group(1))) for m in re.finditer(r'\((\d+)\*\(\(\(',st)]
for m in re.finditer(r'\(\(([\d.e+-]+)\*x(\d+)\)/\(\(\(\(\(\(\.5\*x(\d+)\)\*x(\d+)\)\*\(x(\d+) \+ x(\d+)\)\) \+ 1e-6\)\^\.33333\) \+ 1e-6\)\)',st): c,q,a,b,_,_=m.groups(); T.append([float(c),int(q),int(a),int(b),None])
for m in re.finditer(r'\(\(([\d.e+-]+)\*x(\d+)\)/\(\(\(\(([\d.e+-]+)\*x(\d+)\)\*\(([\d.e+-]+) \+ (\(\.5\*)?x(\d+)\)?\)\) \+ 1e-6\)\^\.33333\)\)',st): c,q,k,a,k2,h,_=m.groups(); T.append([float(c),int(q),int(a),None,float(k) if h else float(k2)])
print('terms',len(T),'coefs',sorted(set(re.findall(r'\((\d+)\*\(\(',st))),'tail',st[-700:]); 
K0=146.
def hh(a,b): return (.5*a*b*(a+b))**(1/3)
def U(a,b): return (hh(a,b)**.99999*(1+3.4e-10)+1e-6)**.6
def dU(a,b): h=hh(a,b); f=.6*(h**.99999*(1+3.4e-10)+1e-6)**-.4*.99999*h**(-.00001)*(1+3.4e-10)*h/3; return f*(1/a+1/(a+b)),f*(1/b+1/(a+b))
def true(t,x): a=x[t[2]]; b=x[t[3]] if t[3] is not None else t[4]; return K0*(t[0]*x[t[1]]/((.5*a*b*(a+b)+1e-6)**.33333+(1e-6 if t[3] is not None else 0)))**.6
print('area cost by terms',sum(true(t,X) for t in T),'objective nonlinear part',objective(P,X)-sum(c*X[j] for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c))
act=[(t[1],round(float(X[t[1]]),1),round(float(X[t[2]]),1),round(float(X[t[3]]),1) if t[3] else t[4],round(true(t,X),1)) for t in T if X[t[1]]>1e-6]; print('active',act); print('units',int(X[P.int].sum()),'util',10*X[75:80].sum()+200*X[80:85].sum(), 'CU',X[75:80].round(1),'HU',X[80:85].round(1))
nz=lambda k:{j:c for j,c in P.J[k].items() if c}
from collections import Counter
C=Counter()
for k in range(P.m):
    r=nz(k); key=(len(r),P.cl[k]==P.cu[k]); C[key]+=1
    if C[key]<=2: print(k,P.cl[k],r,P.cu[k])
print(C); print('fixed0',[j for j in range(n) if P.lb[j]==P.ub[j]][:30],'bounds',[(j,P.lb[j],P.ub[j]) for j in (0,2,75,80,85,100,160,165,170,175,180,199,200)])
print(len([1 for j in range(n) if X[j]<P.lb[j]-1e-9]), 'spec', re.findall(r'\(1e-6 \+ \(([\d.]+)\*x(\d+)\)\)',st)[:25])
# ---- piecewise MILP
C0=25*K0*(1e-6)**.6; rng=np.random.default_rng(1); lb=np.array(P.lb,float); ub=np.array(P.ub,float); inf=np.inf; I=set(P.int)
rows=[(nz(k),P.cl[k],P.cu[k]) for k in range(P.m)]; NT=len(T)
glin=np.zeros(n)
for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)): glin[j]=c
for t in T:
    q=t[1]
    if q>=75: glin[q]+=200 if q>=80 else 10
def low(x): return glin@x+sum(true(t,x) for t in T if t[1]<80)+K0*sum((true(t,x)/K0)**(1/.6) for t in T if t[1]>=80)**.6
for _ in range(20):
    x=rng.uniform(10,60,n); x[[int(j) for _,j in re.findall(r'\(1e-6 \+ \(([\d.]+)\*x(\d+)\)\)',st)]]=0; assert -1e-6<=objective(P,x)-low(x)-C0<.06,(objective(P,x),low(x))
print('objective minus area/utility part at listed point',objective(P,X)-low(X)-C0)
Z=[];AM=[]
for t in T:
    q=t[1]; z=[k for r,l,u in rows if u==0 and l==-inf and len(r)==2 and q in r for k in r if k in I][0]; ub[q]=min([-r[k]/r[q] for r,l,u in rows if u==0 and l==-inf and len(r)==2 and q in r for k in r if k==z]); Z.append(z); am=[]
    for d in (t[2],t[3]):
        if d is None: am.append(t[4]); continue
        best=[]
        for r,l,u in rows:
            if r.get(d)==1 and u<inf and (z in r or q>=75) : 
                o={j:c for j,c in r.items() if j not in(d,z)}; best.append(u-r.get(z,0)-sum(c*(lb[j] if c>0 else ub[j]) for j,c in o.items()))
        am.append(min(best))
    AM.append(am)
print('dt max sample',AM[:4],AM[-6:],'qmax',[ub[t[1]] for t in T][:6])
cuts=[[] for _ in T]            # per unit list of (q0,a0,b0)
BK=[sorted({0.,ub[t[1]]}|({float(X[t[1]])} if X[t[1]]>1 and X[t[1]]<ub[t[1]]-1 else set())) for t in T]
def coef(t,q,a,b):              # p >= A0+Aq q+Aa a+Ab b ; r >= B0+Ba a+Bb b
    u=U(a,b); g1,g2=dU(a,b); k=q*q/u/u; return (q*q/u-2*q*q/u+k*(g1*a+g2*b),2*q/u,-k*g1,-k*g2),(1/u+(g1*a+g2*b)/u/u,-g1/u/u,-g2/u/u)
for t in range(NT):
    for _ in range(60):
        q0,q1=rng.uniform(0,3000,2); a0,b0,a1,b1=rng.uniform(10,250,4); A,B=coef(t,q0,a0,b0); assert q1*q1/U(a1,b1)>=A[0]+A[1]*q1+A[2]*a1+A[3]*b1-1e-9*(1+q1*q1); assert 1/U(a1,b1)>=B[0]+B[1]*a1+B[2]*b1-1e-13
    am=AM[t]; Q=ub[T[t][1]]
    for q in (Q/6,Q/2,Q):
        for f in (.15,.4,.8):
            for g in ((.15,.4,.8) if T[t][3] is not None else (1,)): cuts[t].append((q,max(10,f*am[0]),max(10,g*am[1]) if T[t][3] is not None else T[t][4]))
def build(mip):
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',TH); hi=highspy.kHighsInf; N=[0]
    def var(l,u,c=0.,integer=False): H.addVar(l,min(u,hi)); H.changeColCost(N[0],c); (integer and mip) and H.changeColIntegrality(N[0],highspy.HighsVarType.kInteger); N[0]+=1; return N[0]-1
    def row(r,l,u): H.addRow(max(l,-hi),min(u,hi),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float))
    for j in range(n): var(lb[j],ub[j],glin[j],j in I)
    for r,l,u in rows: row(r,l,u)
    cH=var(0,inf,1.); V=[]
    for t in range(NT):
        c_,q,a,b,C=T[t]; hu=q>=80; ct=var(0,inf,0. if hu else 1.); w=K0*c_**.6; cr={ct:1.}; S={Z[t]:-1.}; SQ={q:-1.}; Sa={a:-1.}; Sb={b:-1.} if b is not None else None; pcs=[]
        if hu: row({cH:1.,ct:-1.},0,inf)
        for ql,qu in zip(BK[t][:-1],BK[t][1:]):
            y=var(0,1,0.,True); qk=var(0,qu); ak=var(0,AM[t][0]); bk=var(0,AM[t][1]); p=var(0,inf); r=var(0,inf); be=(qu**.6-ql**.6)/(qu-ql); al=ql**.6-be*ql; al=max(al,0.)
            cr[p]=-w*be/(ql+qu); cr[r]=-w*(al+be*ql*qu/(ql+qu)); S[y]=1.; SQ[qk]=1.; Sa[ak]=1.
            row({qk:1.,y:-qu},-inf,0); row({qk:1.,y:-ql},0,inf); row({ak:1.,y:-AM[t][0]},-inf,0); row({ak:1.,y:-10.},0,inf)
            if b is not None: Sb[bk]=1.; row({bk:1.,y:-AM[t][1]},-inf,0); row({bk:1.,y:-10.},0,inf)
            else: row({bk:1.,y:-C},0,0)
            for (q0,a0,b0) in cuts[t]:
                A,B=coef(t,q0,a0,b0)
                if q0>=.5*ql and q0<=2*qu: row({p:1.,y:-A[0],qk:-A[1],ak:-A[2],bk:-A[3]},-1e-9*(1+abs(A[0])),inf)
                row({r:1.,y:-B[0],ak:-B[1],bk:-B[2]},-1e-12,inf)
            pcs.append((ql,qu,y,qk,ak,bk,p,r))
        row(cr,0,inf); row(S,0,0); row(SQ,0,0); row(Sa,-inf,0)
        if b is not None: row(Sb,-inf,0)
        V.append((ct,pcs))
    return H,V
def separate(x,V,tol):
    add=0
    for t in range(NT):
        ct,pcs=V[t]
        for ql,qu,y,qk,ak,bk,p,r in pcs:
            yy=x[y]
            if yy<1e-4: continue
            q,a,b=x[qk]/yy,min(max(x[ak]/yy,10.),AM[t][0]),max(x[bk]/yy,10.); u=U(a,b); w=K0*T[t][0]**.6; be=(qu**.6-ql**.6)/(qu-ql); al=max(ql**.6-be*ql,0)
            if yy*w*(be/(ql+qu)*max(q*q/u-x[p]/yy,0)+(al+be*ql*qu/(ql+qu))*max(1/u-x[r]/yy,0))>tol: cuts[t].append((q,a,b)); add+=1
    return add
t0=time.time(); lbd=-inf
for it in range(12):
    H,V=build(False); H.run(); v=H.getInfo().objective_function_value; add=separate(np.array(H.getSolution().col_value),V,5.); print('LP',it,round(v,2),'cuts',sum(map(len,cuts)),add,round(time.time()-t0),flush=True)
    if not add: break
best=inc; bx=X.copy()
for it in range(60):
    H,V=build(True); H.setOptionValue('mip_rel_gap',2e-5 if it>3 else 1e-3); H.setOptionValue('time_limit',max(30.,TL-(time.time()-t0))); H.run(); inf_=H.getInfo(); lbd=max(lbd,min(inf_.mip_dual_bound+C0,best)); x=np.array(H.getSolution().col_value); y=x[:n].copy(); 
    for j in I: y[j]=round(y[j])
    for t in range(NT):
        if y[T[t][1]]<1e-9: continue
        for d in (T[t][2],T[t][3]):
            if d is not None: y[d]=min(u-sum(c*y[j] for j,c in r.items() if j!=d) for r,l,u in rows if r.get(d)==1 and u<inf)
    vi=violation(P,y); ob=objective(P,y)
    if vi<1e-6 and ob<best-1e-6: best=ob; bx=y.copy(); print('  *** better point',ob,vi)
    add=separate(x,V,1.); ref=0
    for t in range(NT):
        q=y[T[t][1]]
        if q>1:
            gap=true(T[t],y)-x[V[t][0]]; d=min(abs(q-b) for b in BK[t])
            if gap>3 and d>.02*q: BK[t]=sorted(BK[t]+[float(q)]); ref+=1
    print('MILP',it,'bound %.3f lbd %.3f point %.3f viol %.1e best %.3f gap %.2e nodes %d cuts+%d pieces+%d %.0fs'%(inf_.mip_dual_bound,lbd,ob,vi,best,(best-lbd)/best,inf_.mip_node_count,add,ref,time.time()-t0),flush=True)
    if (best-lbd)/best<8e-5 or time.time()-t0>TL or (not add and not ref): break
r=rec(nm,float(lbd),'numeric','piecewise MILP (HiGHS) on heat loads: chord of q^.6, convex q^2/LMTD^.6 and LMTD^-.6 cuts, disaggregated pieces',x=list(bx)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
