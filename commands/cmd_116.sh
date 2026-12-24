# recorded: sssd18-08persp
cd . && cat > coneoa.py <<'EOF'
"""Outer approximation for mixed-integer models whose only nonlinear rows are (i) sum a_i x_i^2 <= c z^2 with z>=0 (second-order cones) or (ii) x*b + x*a - a*b <= 0, a,b>=0 (x <= ab/(a+b), concave).
All cuts are globally valid tangents, so the MILP bound of HiGHS is a valid dual bound.  usage: coneoa.py name seconds threads [gap]"""
import sys,time,numpy as np,highspy; from nl import *; from ledger import rec
def quad(e,s,o):
    k=e[0]
    if k in('+',): [quad(b,s,o) for b in e[1:]]
    elif k=='neg': quad(e[1],-s,o)
    elif k=='-': quad(e[1],s,o); quad(e[2],-s,o)
    elif k=='^': assert e[1][0]=='v' and float(e[2][1])==2; j=e[1][1]; o[j,j]=o.get((j,j),0)+s
    elif k=='*' and e[1][0]=='n' and len(e)==3: quad(e[2],s*float(e[1][1]),o)
    elif k=='*' and len(e)==3:
        a,b=e[1:]
        while a[0]=='*' and a[1][0]=='n': s*=float(a[1][1]); a=a[2]
        while b[0]=='*' and b[1][0]=='n': s*=float(b[1][1]); b=b[2]
        assert a[0]==b[0]=='v',e; q=tuple(sorted((a[1],b[1]))); o[q]=o.get(q,0)+s
    elif k=='n': assert float(e[1])==0
    else: raise ValueError(str(e)[:120])
    return o
def main(nm,TL,th,gap):
    P=read(nm); isn=lambda e:not e or (e[0]=='n' and float(e[1])==0); lin=[];soc=[];har=[]; assert not P.obj or P.obj[0]=='n'; g=np.array([P.g.get(j,0) if isinstance(P.g,dict) else P.g[j] for j in range(P.n)],float); sg=1 if P.sense=='min' else -1; const=float(P.obj[1]) if P.obj else 0.
    for k in range(P.m):
        r={j:c for j,c in P.J[k].items() if c}
        if isn(P.con[k]): lin.append((P.cl[k],P.cu[k],r)); continue
        q=quad(P.con[k],1.,{})
        if all(a==b for a,b in q) and sum(c<0 for c in q.values())==1:
            assert not r and P.cl[k]==-np.inf and P.cu[k]==0; z=[a for (a,_),c in q.items() if c<0][0]; soc.append((z,-q[z,z],[(a,c) for (a,_),c in q.items() if c>0]))
        else:
            assert not r and P.cl[k]==-np.inf and P.cu[k]==0 and len(q)==3; neg=[p for p,c in q.items() if c<0]; assert len(neg)==1 and all(abs(c)==1 for c in q.values()); a,b=neg[0]; x=(set(sum([list(p) for p in q],[]))-{a,b}).pop(); assert q.get(tuple(sorted((x,a))))==1 and q.get(tuple(sorted((x,b))))==1 and P.lb[a]>=0 and P.lb[b]>=0; har.append((x,a,b))
    # z>=0 must hold: by its bound, or because a defining equation makes it a nonnegative combination of nonnegative variables
    pos=lambda j:P.lb[j]>=0; dfn={}
    for l,u,r in lin:
        if l==u and len(r)<=6:
            for j in r: dfn.setdefault(j,[]).append((l,r))
    badz=0
    for z,_,_ in soc:
        ok=pos(z)
        for l,r in dfn.get(z,[]):
            ok|=all(-c/r[z]>=0 and pos(j) for j,c in r.items() if j!=z) and l/r[z]>=0
        badz+=not ok
    print(nm,P.sense,'n',P.n,'ints',len(P.int),'soc',len(soc),'harmonic',len(har),'cones without proven z>=0:',badz,flush=True); assert badz==0
    X=[solx(P,q) for q in readsol(nm).values()]; X=[x for x in X if violation(P,x)<1e-5]; x0=np.array(min(X,key=lambda x:sg*objective(P,x))); best=objective(P,x0); print('listed',best,'viol %.1e'%violation(P,x0))
    H=highspy.Highs(); inf=highspy.kHighsInf; I=sorted(P.int); C_=highspy.HighsVarType.kContinuous; Z=highspy.HighsVarType.kInteger; idx=np.arange(P.n,dtype=np.int32)
    for a,b in (('output_flag',False),('threads',th),('mip_rel_gap',gap/4),('mip_feasibility_tolerance',1e-7),('primal_feasibility_tolerance',1e-8)): H.setOptionValue(a,b)
    for j in range(P.n): H.addCol(float(sg*g[j]),max(P.lb[j],-inf),min(P.ub[j],inf),0,[],[])
    B=[]
    def add(l,u,r): B.append((max(l,-inf),min(u,inf),[j for j,c in r.items() if c],[float(c) for c in r.values() if c]))
    def flush():
        if B: st=np.cumsum([0]+[len(b[2]) for b in B[:-1]]); H.addRows(len(B),np.array([b[0] for b in B]),np.array([b[1] for b in B]),sum(len(b[2]) for b in B),np.array(st,dtype=np.int32),np.array(sum([b[2] for b in B],[]),dtype=np.int32),np.array(sum([b[3] for b in B],[]))); B.clear()
    for l,u,r in lin: add(l,u,r)
    for z,_,_ in soc: add(0.,np.inf,{z:1.})
    nc=0
    def cut(x,tol):
        nonlocal nc; k=0
        for z,c,q in soc:
            v=np.sqrt(sum(a*x[j]**2 for j,a in q)); w=np.sqrt(c)*x[z]
            if v-w>tol*max(1,abs(w)) and v>1e-9: r={j:a*x[j]/v for j,a in q}; r[z]=r.get(z,0)-np.sqrt(c); r={j:y for j,y in r.items() if abs(y)>1e-11*max(map(abs,r.values()))} if min(abs(y) for y in r.values())>1e-11 else r; add(-np.inf,1e-11,r); k+=1
        for x_,a,b in har:
            A,Bb=max(x[a],0),max(x[b],0); s=A+Bb
            if s<1e-9: 
                if x[x_]>1e-7: add(-np.inf,0,{x_:1.,a:-.25,b:-.25}); k+=1
                continue
            if x[x_]-A*Bb/s>tol: add(-np.inf,1e-12,{x_:1.,a:-(Bb/s)**2,b:-(A/s)**2}); k+=1
        nc+=k; flush(); return k
    flush(); cut(x0,-1e9); t0=time.time(); LP=-np.inf
    for it in range(80):
        H.run(); v=np.array(H.getSolution().col_value); LP=H.getInfo().objective_function_value; k=cut(v,1e-6)
        if not k or time.time()-t0>TL*.3: break
    print('LP bound',sg*LP+const,'cuts',nc,'rounds',it,'%.0fs'%(time.time()-t0),flush=True); bd=LP
    while time.time()-t0<TL:
        H.changeColsIntegrality(P.n,idx,np.array([Z if j in P.int else C_ for j in range(P.n)])); H.setOptionValue('time_limit',H.getRunTime()+max(5.,TL-(time.time()-t0))); H.setSolution(idx,np.asarray(x0,float)); H.run(); inf_=H.getInfo(); bd=max(bd,inf_.mip_dual_bound); v=np.array(H.getSolution().col_value); print('MILP bound',sg*bd+const,'point',sg*inf_.objective_function_value+const,'nodes',inf_.mip_node_count,'cuts',nc,'best',best,'%.0fs'%(time.time()-t0),flush=True)
        if sg*best-(bd+sg*const)<gap*abs(best) or len(v)<P.n: break
        k=cut(v,1e-6); y=v[:P.n].copy(); y[I]=np.round(y[I]); H.changeColsIntegrality(P.n,idx,np.array([C_]*P.n)); [H.changeColBounds(j,y[j],y[j]) for j in I]; k2=0
        for q in range(50):
            H.setOptionValue('time_limit',1e9); H.run(); w=np.array(H.getSolution().col_value)
            if str(H.getModelStatus())!='HighsModelStatus.kOptimal': break
            if violation(P,w)<1e-6 and sg*objective(P,w)<sg*best: best=objective(P,w); x0=w.copy(); print('   better point',best,violation(P,w),flush=True)
            c_=cut(w,1e-7); k2+=c_
            if not c_: break
        [H.changeColBounds(j,P.lb[j],P.ub[j]) for j in I]
        if not k and not k2: break
    r=rec(nm,sg*(bd-1e-7*abs(bd))+const,'numeric','hidden convexity (cones / harmonic means): tangent outer approximation, MILP by HiGHS',x=list(x0)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','improved_dual','closed')},flush=True)
if __name__=='__main__': main(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]) if len(sys.argv)>4 else 8e-5)
EOF
perl -e 'alarm 110; exec @ARGV' .venv/bin/python coneoa.py sssd18-08persp 70 4 2>&1 | cut -c1-240 | tail -12
