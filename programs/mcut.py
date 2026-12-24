"""QUBO/max-cut upper bound: LP over the cut polytope relaxation with odd-cycle inequalities (exact shortest-path separation).
Model obj (max) = const + sum w_e y_e, y_e = cut indicator on graph with extra node 0 for linear terms. Dual bound re-evaluated safely from LP duals."""
from ledger import *; import highspy, numba as nb, time
def qubo(P):
    s=1 if P.sense=='max' else -1; o=full_poly(P)
    if P.m==1:                               # max z s.t. z - q(x) <=0  (or q - z..)
        p=full_poly(P,0); z=[v for v in range(P.n) if v not in P.int]; assert len(z)==1 and {k:v for k,v in o.items() if v}=={(z[0],):1.} and P.sense=='max'; z=z[0]; c=p.pop((z,)); 
        assert (c>0 and P.cl[0]==-math.inf) ; r=P.cu[0]; q={t:-v/c for t,v in p.items()}; q[()]=q.get((),0)+r/c
    else: assert P.m==0; q={t:s*v for t,v in o.items()}
    assert all(len(t)<=2 for t in q); return q,s
def graph(q,bin_):
    """x_i=[node i differs from node 0]; x_i x_j=(x_i+x_j-y_ij)/2"""
    ix={v:k+1 for k,v in enumerate(bin_)}; W={}; c0=0.
    def ad(i,j,w): k=(min(i,j),max(i,j)); W[k]=W.get(k,0)+w
    for t,c in q.items():
        if t==(): c0+=c
        elif len(t)==1 or t[0]==t[1]: ad(0,ix[t[0]],c)
        else: ad(0,ix[t[0]],c/2);ad(0,ix[t[1]],c/2);ad(ix[t[0]],ix[t[1]],-c/2)
    return {k:v for k,v in W.items() if abs(v)>1e-12},c0,len(bin_)+1
@nb.njit(cache=True)
def sep(n,ptr,adj,eid,y,src_list,tol,maxc):
    """for each source: Dijkstra on doubled graph (even/odd # of F-edges): weight y (not in F) or 1-y (in F). odd closed walk length <1 -> violated."""
    out=np.full((src_list.size,2*n+2),-1,np.int32); val=np.full(src_list.size,9.); INF=1e9; heapv=np.empty(4*ptr[n]+8); heapi=np.empty(4*ptr[n]+8,np.int64)
    for k in range(src_list.size):
        s=src_list[k]; d=np.full(2*n,INF); pr=np.full(2*n,-1,np.int64); pe=np.full(2*n,-1,np.int64); d[s]=0.; hs=1; heapv[0]=0.; heapi[0]=s; done=np.zeros(2*n,np.uint8)
        while hs>0:
            dv=heapv[0]; v=heapi[0]; hs-=1; lv=heapv[hs]; li=heapi[hs]; i=0
            while True:
                c=2*i+1
                if c>=hs: break
                if c+1<hs and heapv[c+1]<heapv[c]: c+=1
                if heapv[c]>=lv: break
                heapv[i]=heapv[c];heapi[i]=heapi[c];i=c
            heapv[i]=lv;heapi[i]=li
            if done[v]: continue
            done[v]=1
            if v==s+n or dv>=1-tol: break
            a=v%n; sd=v//n
            for t in range(ptr[a],ptr[a+1]):
                b=adj[t]; e=eid[t]
                for f in range(2):
                    w=(1-y[e]) if f else y[e]; u=b+n*((sd+f)%2); nd=dv+w
                    if nd<d[u]-1e-12:
                        d[u]=nd;pr[u]=v;pe[u]=2*e+f; i=hs;hs+=1
                        while i>0 and heapv[(i-1)//2]>nd: heapv[i]=heapv[(i-1)//2];heapi[i]=heapi[(i-1)//2];i=(i-1)//2
                        heapv[i]=nd;heapi[i]=u
        if d[s+n]<1-tol:
            val[k]=d[s+n]; v=s+n; c=0
            while v!=s and c<2*n+2: out[k,c]=pe[v]; v=pr[v]; c+=1
    return val,out
def bound(nm,tl=60,log=True,target=None):
    P=read(nm); q,s=qubo(P); W,c0,n=graph(q,sorted(P.int)); E=sorted(W); m=len(E); w=np.array([W[e] for e in E]); T_=table().set_index('name'); t0=time.time()
    deg=[[] for _ in range(n)]
    for k,(a,b) in enumerate(E): deg[a].append((b,k));deg[b].append((a,k))
    ptr=np.cumsum([0]+[len(d) for d in deg]); adj=np.array([b for d in deg for b,_ in d],np.int64); eid=np.array([k for d in deg for _,k in d],np.int64)
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.addVars(m,np.zeros(m),np.ones(m)); h.changeColsCost(m,np.arange(m,dtype=np.int32),-w); rows=[]; seen=set(); it=0; best=math.inf; hist=[]
    # grid of attainable objective values
    from fractions import Fraction as Fr
    cs=[Fr(v).limit_denominator(10**6) for t,v in q.items() if t!=() and v]; g=None
    if all(abs(float(c)-q_)<1e-12 for c,q_ in zip(cs,[v for t,v in q.items() if t!=() and v])):
        L=math.lcm(*[c.denominator for c in cs]); g=Fr(math.gcd(*[int(c*L) for c in cs]),L)
    lowcnt=0
    while time.time()-t0<tl:
        h.run(); assert h.getModelStatus()==highspy.HighsModelStatus.kOptimal; sol=h.getSolution(); y=np.clip(np.array(sol.col_value),0,1); dual=np.array(sol.row_dual); v=c0-h.getObjectiveValue(); it+=1
        # safe re-evaluation: rows a'y<=r, multipliers lam>=0
        lam=np.maximum(-dual,0) if len(rows) else np.zeros(0); red=w.copy(); B=c0
        for (idx,sg,r),l in zip(rows,lam):
            if l: red[idx]-=l*sg; B+=l*r
        ub=B+np.maximum(red,0).sum(); ub+=1e-11*(abs(B)+np.abs(red).sum()); best=min(best,ub); hist.append(v)
        src=np.arange(n) if n<1500 else np.random.default_rng(it).permutation(n)[:1200]
        val,out=sep(n,ptr,adj,eid,y,src,1e-4,0); add=0
        for k in np.argsort(val):
            if val[k]>1-1e-4 or add>=max(300,m//4): break
            c=out[k];c=c[c>=0]; e=c//2; f=c%2
            if len(np.unique(e))<len(e): continue
            key=tuple(sorted(c.tolist()))
            if key in seen: continue
            seen.add(key); sg=np.where(f==1,1.,-1.); r=float(f.sum()-1); h.addRow(-1e30,r,len(e),e.astype(np.int32),sg); rows.append((e,sg,r)); add+=1
        if add==0: break
        if len(rows)>6*m:      # purge slack rows
            act=[k for k,(e,sg,r) in enumerate(rows) if sg@y[e]<r-1e-3]; 
            if act: h.deleteRows(len(act),np.array(act,dtype=np.int32)); dl=set(act); rows=[a for k,a in enumerate(rows) if k not in dl]
    fl=best
    if g:   # round down to the attainable grid (offset = constant)
        off=Fr(q.get((),0.)).limit_denominator(10**6); fl=float(math.floor((Fr(best+1e-9)-off)/g)*g+off)
    r=T_.loc[nm]; print(nm,'nodes',n,'edges',m,'it',it,'rows',len(rows),'LP bound %.6f'%(s*best),'rounded',s*fl,'grid',g,'complete' if add==0 else 'time limit','listed',r.dualbound,r.primalbound,'%.0fs'%(time.time()-t0),flush=True)
    return P,s*fl,(W,c0,n,E,w,y,rows,q,s,g)
if __name__=='__main__':
    for nm in sys.argv[2:]:
        P,b,_=bound(nm,float(sys.argv[1])); rec(nm,b,'numeric','odd-cycle LP bound for max-cut; bound recomputed from LP multipliers, rounded to the attainable objective grid')
