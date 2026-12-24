# recorded: supplychainr1_053050
cd . && cat > concpwl.py <<'EOF'
"""min  lin + sum c_i sqrt(eps+x_i) (c_i>0) over mixed-integer linear rows.  Chords of a concave function underestimate it, so a piecewise-chord MILP with adaptively added breakpoints gives valid bounds. usage: name seconds threads"""
import sys,time,re,numpy as np,highspy; from nl import *; from ledger import rec
nm,TL,th=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); P=read(nm); lin=np.array([P.g.get(j,0) if isinstance(P.g,dict) else P.g[j] for j in range(P.n)],float); C={};EP={};c0=0.
def walk(e,s):
    global c0
    k=e[0]
    if k=='+': [walk(b,s) for b in e[1:]]
    elif k=='neg': walk(e[1],-s)
    elif k=='n': c0+=s*float(e[1])
    elif k=='v': lin[e[1]]+=s
    elif k=='*' and e[1][0]=='n' and len(e)==3: walk(e[2],s*float(e[1][1]))
    elif k=='sqrt': a=e[1]; assert a[0]=='+' and a[1][0]=='n' and a[2][0]=='v' and len(a)==3 and s>0; j=a[2][1]; assert j not in C; C[j]=s; EP[j]=float(a[1][1])
    else: raise ValueError(str(e)[:200])
walk(P.obj,1.); assert P.sense=='min' and all(not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0) for k in range(P.m)); V=sorted(C); f=lambda j,x:C[j]*np.sqrt(EP[j]+max(x,0)); ev=lambda x:c0+lin@x+sum(f(j,x[j]) for j in V)
X=[solx(P,q) for q in readsol(nm).values()]; X=[x for x in X if violation(P,x)<1e-5]; x0=np.array(min(X,key=lambda x:objective(P,x))); best=objective(P,x0); print(nm,'listed',best,'mine',ev(x0),'viol %.1e'%violation(P,x0),'sqrt terms',len(V),flush=True)
inf=highspy.kHighsInf; I=set(P.int); BP={j:[max(0.,P.lb[j]),P.ub[j]] for j in V}
for j in V:                                          # start: listed point plus a geometric grid
    l,u=BP[j]
    if u-l<=20 and float(l).is_integer() and float(u).is_integer(): BP[j]=sorted({l,min(l+1,u),min(l+3,u),u,float(round(min(max(x0[j],l),u)))})
    else: BP[j]=sorted({l,u,min(max(x0[j],l),u)}|{u*q for q in (.02,.08,.25,.5)})
def build():
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',th); H.setOptionValue('mip_rel_gap',2e-5); H.setOptionValue('mip_feasibility_tolerance',1e-7)
    col=[(lin[j],P.lb[j],P.ub[j],j in I) for j in range(P.n)]; rows=[(P.cl[k],P.cu[k],{j:c for j,c in P.J[k].items() if c}) for k in range(P.m)]; start=list(x0)
    for j in V:
        b=BP[j]; r0={j:-1.};r1={}
        k0=next(k for k in range(len(b)-1) if x0[j]<=b[k+1]+1e-9)
        for k in range(len(b)-1):
            s=(f(j,b[k+1])-f(j,b[k]))/(b[k+1]-b[k]); a=f(j,b[k])-s*b[k]; sc=max(1.,b[-1]/100); d=len(col); col.append((a,0.,1.,True)); col.append((s*sc,0.,b[k+1]/sc,False)); start+=[float(k==k0),x0[j]/sc if k==k0 else 0.]
            rows.append((0.,inf,{d+1:1.,d:-b[k]/sc})); rows.append((-inf,0.,{d+1:1.,d:-b[k+1]/sc})); r0[d+1]=sc;r1[d]=1.
        rows.append((0.,0.,r0)); rows.append((1.,1.,r1))
    n=len(col); H.addCols(n,np.array([c[0] for c in col],float),np.array([max(c[1],-inf) for c in col]),np.array([min(c[2],inf) for c in col]),0,np.zeros(n,np.int32),np.zeros(0,np.int32),np.zeros(0)); z=[(max(l,-inf),min(u,inf),list(r),list(map(float,r.values()))) for l,u,r in rows]
    H.addRows(len(z),np.array([a[0] for a in z]),np.array([a[1] for a in z]),sum(len(a[2]) for a in z),np.cumsum([0]+[len(a[2]) for a in z[:-1]]).astype(np.int32),np.array(sum([a[2] for a in z],[]),np.int32),np.array(sum([a[3] for a in z],[])))
    H.changeColsIntegrality(n,np.arange(n,dtype=np.int32),np.array([highspy.HighsVarType.kInteger if c[3] else highspy.HighsVarType.kContinuous for c in col])); S=highspy.HighsSolution(); S.col_value=start; H.setSolution(S); return H
t0=time.time(); bd=-np.inf
while time.time()-t0<TL:
    H=build(); H.setOptionValue('time_limit',max(20.,min(TL-(time.time()-t0),TL/2.5))); H.run(); i=H.getInfo(); bd=max(bd,i.mip_dual_bound+c0); v=np.array(H.getSolution().col_value)[:P.n]; o=ev(v); 
    if o<best and violation(P,v)<1e-6: best,x0=o,v.copy()
    err=sorted(((f(j,v[j])-np.interp(v[j],BP[j],[f(j,b) for b in BP[j]]),j) for j in V),reverse=True); print('breakpoints',sum(map(len,BP.values())),'bound',bd,'milp point',i.objective_function_value+c0,'true',o,'best',best,'nodes',i.mip_node_count,'chord error %.3g'%sum(e for e,_ in err),'%.0fs'%(time.time()-t0),flush=True)
    if best-bd<8e-5*abs(best): break
    add=0
    for e,j in err:
        if e>1e-6*abs(best)/len(V)*10:
            q=v[j] if BP[j][-1]>20 else float(round(v[j])); 
            if min(abs(q-b) for b in BP[j])>1e-6*max(1,q): BP[j]=sorted(BP[j]+[q]); add+=1
    if not add and str(H.getModelStatus())=='HighsModelStatus.kOptimal': break
r=rec(nm,bd-1e-7*abs(bd),'numeric','concave square-root costs replaced by adaptively refined chords (underestimators); MILP by HiGHS',x=list(x0)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','improved_dual','closed')},flush=True)
EOF
perl -e 'alarm 114; exec @ARGV' .venv/bin/python concpwl.py supplychainr1_053050 80 4 2>&1 | cut -c1-240 | tail; cat runs/oa_uc1.log | cut -c1-200
