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
    P=read(nm); isn=lambda e:not e or (e[0]=='n' and float(e[1])==0); lin=[];soc=[];har=[];rot=[]; assert not P.obj or P.obj[0]=='n','obj'; g=np.array([P.g.get(j,0) if isinstance(P.g,dict) else P.g[j] for j in range(P.n)],float); sg=1 if P.sense=='min' else -1; const=float(P.obj[1]) if P.obj else 0.
    for k in range(P.m):
        r={j:c for j,c in P.J[k].items() if c}
        if isn(P.con[k]): lin.append((P.cl[k],P.cu[k],r)); continue
        t=P.con[k]                                   # (C-sum F)*w - C*sum F >= 0  with a row sum F <= C z, z binary  =>  F (w + C z) <= C w z  (perspective form)
        if t[0]=='+' and t[1][0]=='*' and t[1][1][0]=='+' and t[1][1][1][0]=='n' and P.cl[k]==0:
            C=float(t[1][1][1][1]); w=t[1][2][1]; F=[u[1][1] for u in t[1][1][2:]]; assert all(u[0]=='neg' and u[1][0]=='v' for u in t[1][1][2:]) and all(u[0]=='*' and float(u[1][1])==-C for u in t[2:]) and sorted(u[2][1] for u in t[2:])==sorted(F) and P.lb[w]>=0 and not r
            zz=[[j for j in P.J[q] if j in P.int and P.J[q][j]==-C] for q in range(P.m) if P.cu[q]==0 and P.cl[q]==-np.inf and set(j for j,c in P.J[q].items() if c==1)==set(F)]; assert len(zz)==1 and len(zz[0])==1; har.append((tuple(F),w,zz[0][0],1.,C,C)); continue
        q=quad(P.con[k],1.,{})
        if all(a==b for a,b in q) and sum(c<0 for c in q.values())==1:
            assert not r and P.cl[k]==-np.inf and P.cu[k]==0; z=[a for (a,_),c in q.items() if c<0][0]; soc.append((z,-q[z,z],[(a,c) for (a,_),c in q.items() if c>0]))
        elif sum(a!=b for a,b in q)==1 and [c for (a,b),c in q.items() if a!=b][0]<0 and all(c>0 for (a,b),c in q.items() if a==b) and P.cl[k]==-np.inf:   # sum a x^2 <= c u v
            assert not r and P.cu[k]==0; (u,v),c=[(p,-c) for p,c in q.items() if p[0]!=p[1]][0]; assert P.lb[u]>=0 and P.lb[v]>=0; rot.append((u,v,c,[(a,cc) for (a,b),cc in q.items() if a==b]))
        else:
            assert not r and P.cl[k]==-np.inf and P.cu[k]==0 and len(q)==3; neg=[p for p,c in q.items() if c<0]; assert len(neg)==1; a,b=neg[0]; x=(set(sum([list(p) for p in q],[]))-{a,b}).pop(); al,be=q[tuple(sorted((x,a)))],q[tuple(sorted((x,b)))]; assert al>0 and be>0 and P.lb[a]>=0 and P.lb[b]>=0; har.append(((x,),a,b,al,be,-q[neg[0]]))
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
    print(nm,P.sense,'n',P.n,'ints',len(P.int),'soc',len(soc),'rotated',len(rot),'harmonic',len(har),'cones without proven z>=0:',badz,flush=True); assert badz==0
    if TL==0: return
    X=[solx(P,q) for q in readsol(nm).values()]; X=[x for x in X if violation(P,x)<1e-5]; x0=np.array(min(X,key=lambda x:sg*objective(P,x))); best=objective(P,x0); print('listed',best,'viol %.1e'%violation(P,x0))
    H=highspy.Highs(); inf=highspy.kHighsInf; I=sorted(P.int); C_=highspy.HighsVarType.kContinuous; Z=highspy.HighsVarType.kInteger; idx=np.arange(P.n,dtype=np.int32)
    for a,b in (('output_flag',False),('threads',th),('mip_rel_gap',gap/4),('mip_feasibility_tolerance',1e-7),('primal_feasibility_tolerance',1e-8)): H.setOptionValue(a,b)
    for j in range(P.n): H.addCol(float(sg*g[j]),max(P.lb[j],-inf),min(P.ub[j],inf),0,[],[])
    EX=[]                                            # long cones: sum a x^2 <= c z^2  ->  t_i >= a x_i^2/(c z), sum t_i <= z
    big=[q for q in soc if len(q[2])>6]; soc=[q for q in soc if len(q[2])<=6]; nx=P.n
    for z,c,q in big:
        e=[]
        for j,a in q: H.addCol(0.,0.,inf,0,[],[]); e.append((j,a/c,nx)); nx+=1
        EX.append((z,e))
    B=[]
    def add(l,u,r): B.append((max(l,-inf),min(u,inf),[j for j,c in r.items() if c],[float(c) for c in r.values() if c]))
    def flush():
        if B: st=np.cumsum([0]+[len(b[2]) for b in B[:-1]]); H.addRows(len(B),np.array([b[0] for b in B]),np.array([b[1] for b in B]),sum(len(b[2]) for b in B),np.array(st,dtype=np.int32),np.array(sum([b[2] for b in B],[]),dtype=np.int32),np.array(sum([b[3] for b in B],[]))); B.clear()
    for l,u,r in lin: add(l,u,r)
    for z,_,_ in soc: add(0.,np.inf,{z:1.})
    for z,e in EX: add(-np.inf,0.,{**{t:1. for _,_,t in e},z:-1.}); add(0.,np.inf,{z:1.})
    nc=0
    def cut(x,tol):
        nonlocal nc; k=0
        for z,e in EX:
            Z0=max(x[z],1e-7)
            for j,a,t in e:
                r0=x[j]/Z0; tv=x[t] if len(x)>t else -1.
                if a*r0*x[j]-tv>tol*1e-2: add(-np.inf,1e-13,{j:2*a*r0,z:-a*r0*r0,t:-1.}); k+=1
        for z,c,q in soc:
            v=np.sqrt(sum(a*x[j]**2 for j,a in q)); w=np.sqrt(c)*x[z]
            if v-w>tol*max(1,abs(w)) and v>1e-9: r={j:a*x[j]/v for j,a in q}; r[z]=r.get(z,0)-np.sqrt(c); r={j:y for j,y in r.items() if abs(y)>1e-11*max(map(abs,r.values()))} if min(abs(y) for y in r.values())>1e-11 else r; add(-np.inf,1e-11,r); k+=1
        for u,v,c,q in rot:                             # v >= sum a (2 x0 x/u0 - x0^2 u/u0^2)/c for every u0>0
            S=sum(a*x[j]**2 for j,a in q)
            if S-c*max(x[u],0)*max(x[v],0)<=tol*max(1,S) or S<1e-14: continue
            u0=x[u];v0=x[v]; 
            if u0<=0 and v0<=0: t=1.
            else: t=np.sqrt(max(u0,1e-6*max(v0,1e-9))/max(v0,1e-6*max(u0,1e-9)))          # u0/v0 on the cone boundary with the same ratio
            U=t*np.sqrt(S/c); al=S/c/U/U; r={j:2*a*x[j]/(c*U) for j,a in q}; m=max(max(abs(y) for y in r.values()),al,1.); r={j:y/m for j,y in r.items() if abs(y)>1e-12*m}; r[u]=-al/m; r[v]=-1./m; add(-np.inf,1e-12,r); k+=1
        for x_,a,b,al,be,ga in har:                  # x <= ga*a*b/(al*a+be*b), concave and homogeneous
            A,Bb=max(x[a],0),max(x[b],0); xv=sum(x[j] for j in x_)
            if al*A+be*Bb<1e-9: 
                if xv<=1e-7: continue
                A,Bb=1/al,1/be
            s=al*A+be*Bb
            if xv-ga*A*Bb/s>tol*max(1,xv): add(-np.inf,1e-12,{**{j:1. for j in x_},a:-ga*be*(Bb/s)**2,b:-ga*al*(A/s)**2}); k+=1
        nc+=k; flush(); return k
    flush(); cut(x0,-1e9); t0=time.time(); LP=-np.inf
    for it in range(80):
        H.run(); v=np.array(H.getSolution().col_value); LP=H.getInfo().objective_function_value; k=cut(v,1e-6)
        if not k or time.time()-t0>TL*.3: break
    print('LP bound',sg*LP+const,'cuts',nc,'rounds',it,'%.0fs'%(time.time()-t0),flush=True); bd=LP
    while time.time()-t0<TL:
        H.changeColsIntegrality(P.n,idx,np.array([Z if j in P.int else C_ for j in range(P.n)])); H.setOptionValue('time_limit',H.getRunTime()+max(5.,TL-(time.time()-t0))); S_=highspy.HighsSolution(); S_.col_value=[float(t) for t in x0[:P.n]]+[float(a*x0[j]**2/max(x0[z],1e-12)) for z,e in EX for j,a,t in e]; H.setSolution(S_); H.run(); inf_=H.getInfo(); bd=max(bd,inf_.mip_dual_bound); v=np.array(H.getSolution().col_value); print('MILP bound',sg*bd+const,'point',sg*inf_.objective_function_value+const,'nodes',inf_.mip_node_count,'cuts',nc,'best',best,'%.0fs'%(time.time()-t0),flush=True)
        if sg*best-(bd+sg*const)<gap*abs(best) or len(v)<P.n: break
        k=cut(v,1e-6); y=v[:P.n].copy(); y[I]=np.round(y[I]); H.changeColsIntegrality(P.n,idx,np.array([C_]*P.n)); [H.changeColBounds(j,y[j],y[j]) for j in I]; k2=0
        for q in range(50):
            H.setOptionValue('time_limit',1e9); H.run(); w=np.array(H.getSolution().col_value); wf=w; w=w[:P.n]
            if str(H.getModelStatus())!='HighsModelStatus.kOptimal': break
            if violation(P,w)<1e-6 and sg*objective(P,w)<sg*best: best=objective(P,w); x0=w.copy(); print('   better point',best,violation(P,w),flush=True)
            c_=cut(wf,1e-7); k2+=c_
            if not c_: break
        [H.changeColBounds(j,P.lb[j],P.ub[j]) for j in I]
        if not k and not k2: break
    r=rec(nm,sg*(bd-1e-7*abs(bd))+const,'numeric','hidden convexity (cones / harmonic means): tangent outer approximation, MILP by HiGHS',x=list(x0)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','improved_dual','closed')},flush=True)
if __name__=='__main__': main(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]) if len(sys.argv)>4 else 8e-5)
