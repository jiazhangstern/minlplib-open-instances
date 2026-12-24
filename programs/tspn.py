"""tspn: ellipsoid neighbourhoods; min sum y_e |x_i-x_j| over degree-2 edge sets satisfying the rows present in the model.
node bound = SOCP over the selected edges (joint points) + LP over the remaining edges priced at their individual minimum distances."""
from ledger import *; import clarabel, scipy.sparse as sp, heapq, time, highspy
def parse(nm):
    P=read(nm); Z=sorted(P.int); C=[v for v in range(P.n) if v not in P.int]; E={}
    def walk(e):
        if e[0]=='+':
            for a in e[1:]: yield from walk(a)
        else: yield e
    def vs(e): return {e[1]} if e[0]=='v' else set() if e[0]=='n' else set().union(*map(vs,e[1:]))
    rng=np.random.default_rng(0)
    for e in walk(P.obj):
        assert e[0]=='*'; z=next(a for a in e[1:] if a[0]=='v'); s=next(a for a in e[1:] if a is not z); v=sorted(vs(s)); assert len(v)==4 and z[1] in P.int; E[z[1]]=(s,v)
    assert not any(P.g.values()) and set(E)==set(Z)
    ell=[];rows=[]
    for k in range(P.m):
        p=full_poly(P,k)
        if any(len(t)==2 for t in p): 
            v=sorted({a for t in p for a in t}); assert len(v)==2 and all(len(set(t))==1 for t in p) and P.cl[k]==-math.inf; ell.append((v,p,P.cu[k]))
        else: rows.append(({t[0]:c for t,c in p.items()},P.cl[k],P.cu[k]))
    node={}; 
    for i,(v,_,_) in enumerate(ell):
        for a in v: node[a]=i
    ed={}
    for z,(s,v) in E.items():
        a,b=[[q for q in v if node[q]==i] for i in sorted({node[q] for q in v})]; ed[z]=(node[a[0]],node[b[0]])
        for _ in range(3):
            x=rng.uniform(0,50,P.n); assert abs(ev(s,x,P)-math.dist([x[q] for q in ell[ed[z][0]][0]],[x[q] for q in ell[ed[z][1]][0]]))<1e-9
    return P,ell,rows,ed
class Geo:
    def __init__(s,P,ell):
        s.P=P; s.E=[]
        for v,p,u in ell:
            q=[p[(a,a)] for a in v]; l=[p.get((a,),0.) for a in v]; c=[-l[i]/(2*q[i]) for i in(0,1)]; r=u+sum(q[i]*c[i]**2 for i in (0,1)); s.E.append((v,[math.sqrt(a/r) for a in q],c))
        s.mem={}
    def __call__(s,edges):
        """min total length of 'edges' (pairs of nodes); returns (dual lower bound, primal points)"""
        key=frozenset(edges)
        if key in s.mem: return s.mem[key]
        nd=sorted({i for e in edges for i in e}); ix={i:2*k for k,i in enumerate(nd)}; m=len(edges); n=2*len(nd)+m; I=[];J=[];V=[];b=[];K=[];r=0
        bx=0
        for i in nd:
            for t in (0,1):
                a=s.E[i][0][t]; I+= [r,r+1];J+=[ix[i]+t]*2;V+=[1.,-1.];b+=[s.P.ub[a],-s.P.lb[a]];r+=2
        K.append(clarabel.NonnegativeConeT(r))
        for i in nd:
            _,w,c=s.E[i]; b.append(1.);r+=1
            for t in (0,1): I.append(r);J.append(ix[i]+t);V.append(-w[t]);b.append(-w[t]*c[t]);r+=1
            K.append(clarabel.SecondOrderConeT(3))
        for k,(i,j) in enumerate(edges):
            I.append(r);J.append(2*len(nd)+k);V.append(-1.);b.append(0.);r+=1
            for t in (0,1): I+=[r,r];J+=[ix[i]+t,ix[j]+t];V+=[-1.,1.];b.append(0.);r+=1
            K.append(clarabel.SecondOrderConeT(3))
        c=np.zeros(n);c[2*len(nd):]=1; q=clarabel.DefaultSettings(); q.verbose=False; q.max_threads=1
        R=clarabel.DefaultSolver(sp.csc_matrix((n,n)),c,sp.csc_matrix((V,(I,J)),shape=(r,n)),np.array(b),K,q).solve()
        assert str(R.status) in('Solved','AlmostSolved'),R.status
        z=np.array(R.z); lb=-float(np.dot(b,z)); 
        # correct for dual residual A'z+c != 0 : coordinates are boxed, distances are within [0,1000]
        A=sp.csc_matrix((V,(I,J)),shape=(r,n)); res=A.T@z+c; mx=np.array([max(abs(s.P.ub[s.E[i][0][t]]),abs(s.P.lb[s.E[i][0][t]])) for i in nd for t in(0,1)]+[1000.]*m); lb-=float(np.abs(res)@mx)
        x=np.array(R.x); s.mem[key]=(lb,{i:x[ix[i]:ix[i]+2] for i in nd}); return s.mem[key]
def solve(nm,tl=60,log=True):
    P,ell,rows,ed=parse(nm); G=Geo(P,ell); Z=sorted(ed); t0=time.time(); dm={z:max(0,G([ed[z]])[0]) for z in Z}
    def lp(on,off):
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); ix={z:k for k,z in enumerate(Z)}
        for z in Z: h.addVar(1. if z in on else 0.,0. if z in off else 1.); h.changeColCost(ix[z],0. if z in on else dm[z])
        for l,a,b in rows: h.addRow(max(a,-1e30),min(b,1e30),len(l),np.array([ix[v] for v in l],dtype=np.int32),np.array(list(l.values()),float))
        h.run()
        if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: return math.inf,None
        sol=h.getSolution(); assert len(list(sol.col_value))==len(Z)
        return h.getObjectiveValue(),dict(zip(Z,list(sol.col_value)))
    ub=math.inf; best=None; T_=table().set_index('name'); pb=T_.primalbound[nm]
    def cost(on): return G([ed[z] for z in sorted(on)]) if on else (0.,{})
    def full(y):
        F=[z for z in Z if y[z]>.5]; g,pts=cost(F); x=np.zeros(P.n); 
        for i,(v,w,c) in enumerate(G.E):
            q=pts[i].copy(); f=math.hypot(*(w[t]*(q[t]-c[t]) for t in(0,1)))
            if f>1-1e-12: q=np.array([c[t]+(q[t]-c[t])*(1-1e-12)/f for t in(0,1)])
            for t in(0,1): x[v[t]]=min(max(q[t],P.lb[v[t]]),P.ub[v[t]])
        for z in F: x[z]=1.
        return objective(P,x),violation(P,x),x
    H=[];cnt=0
    def push(on,off):
        nonlocal cnt,ub,best
        l,y=lp(on,off)
        if y is None or l>=ub: return
        g=cost(on)[0]; b=g+l
        if b>=ub-1e-7*ub: return
        if all(min(a,1-a)<1e-7 for a in y.values()):
            o,v,x=full(y)
            if v<1e-8 and o<ub: ub,best=o,x
        cnt+=1; heapq.heappush(H,(b,cnt,on,off,y))
    push(frozenset(),frozenset())
    while H and time.time()-t0<tl:
        b,_,on,off,y=heapq.heappop(H)
        if b>=ub*(1-1e-7): heapq.heappush(H,(b,0,on,off,y)); break
        c=[z for z in Z if z not in on and z not in off and y[z]>1e-7]
        if not c: continue                                  # all support selected: its exact cost already entered ub
        deg={}
        for z in on:
            for i in ed[z]: deg[i]=deg.get(i,0)+1
        def score(z): i,j=ed[z]; return (min(y[z],1.)*(1+deg.get(i,0)+deg.get(j,0)),dm[z])
        z=max(c,key=score); push(on|{z},off); push(on,off|{z})
    lb=min([a[0] for a in H]+[ub*(1-1e-7)]); print(nm,'nodes',cnt,'open',len(H),'lb %.8f ub %.8f'%(lb,ub),'listed',T_.dualbound[nm],pb,'%.0fs'%(time.time()-t0),flush=True)
    rec(nm,lb,'numeric','branch and bound over edge sets with second-order-cone distance bounds (dual values, residual-corrected)',x=best,optimal=(ub-lb)<=1.1e-7*ub)
if __name__=='__main__': solve(sys.argv[1],float(sys.argv[2]))
