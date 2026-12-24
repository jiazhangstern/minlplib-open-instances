"""water: enumeration of the extreme-point structures. T = pipes that may exceed the minimum diameter (forest); all other pipes have d=0.15, so q=sign(D)*sqrt(|D|/Kmax).
case s1=2.5 / s1=0: T spanning tree of the 8 nodes; case both sources basic: T = two trees, one per source."""
from wdn import *; from itertools import combinations; from multiprocessing import Pool
N0=28; ed=[(hi[e]-N0,hj[e]-N0) for e in range(E)]; dem=np.zeros(8)
nodes=[0,1,4,5,6,7,8,9]           # x28,x29,x32..x37
for k in lin:
    J={j:c for j,c in P.J[k].items() if c}
    if P.cl[k]==P.cu[k] and P.cl[k]>0:   # inflow-outflow=demand; identify the node from the pipes
        nd=None
        for v in nodes[2:]:
            if all((v+N0 in (hi[e],hj[e]))==(e in J) for e in range(E)): nd=v
        dem[nodes.index(nd)]=P.cl[k]
ix={v:i for i,v in enumerate(nodes)}; ed=[(ix[a],ix[b_]) for a,b_ in ed]; TOT=dem.sum()
def comps(T):
    c=list(range(8))
    def f(i):
        while c[i]!=i: i=c[i]
        return i
    for e in T:
        a,b_=f(ed[e][0]),f(ed[e][1])
        if a==b_: return None
        c[a]=b_
    return [f(i) for i in range(8)]
def trees():
    out=[]
    for T in combinations(range(E),7):
        if comps(T): out+=[(T,'cap'),(T,'zero')]
    for T in combinations(range(E),6):
        c=comps(T)
        if c and c[0]!=c[1]: out.append((T,'both'))
    return out
def boxes(T,mode,hu,small):
    """flow boxes: non-tree |q|<=small[e]; tree flows by cutting the tree"""
    l=np.zeros(18); u=np.zeros(18); l[16:18]=hu[0]; u[16:18]=hu[1]
    for e in range(E):
        if e not in T: l[e],u[e]=-small[e],small[e]
    if mode=='cap': S=[2.5,TOT-2.5]
    elif mode=='zero': S=[0.,TOT]
    if mode=='both':
        c=comps(T); d1=sum(dem[i] for i in range(8) if c[i]==c[0]); r=sum(small[e] for e in range(E) if e not in T and c[ed[e][0]]!=c[ed[e][1]]); l[14],u[14]=max(0.,d1-r),min(2.5,d1+r); l[15],u[15]=TOT-u[14],TOT-l[14]
        if l[14]>u[14]: return None
    else: l[14]=u[14]=S[0]; l[15]=u[15]=S[1]
    for e in T:
        c=comps([t for t in T if t!=e]); side=[i for i in range(8) if c[i]==c[ed[e][0]]]; net=-sum(dem[i] for i in side); r=sum(small[f] for f in range(E) if f not in T and (ed[f][0] in side)!=(ed[f][1] in side))
        lo=hi_=net
        if 0 in side: lo+=l[14]; hi_+=u[14]
        if 1 in side: lo+=l[15]; hi_+=u[15]
        l[e],u[e]=lo-r,hi_+r
    return l,u
lp=None; REG=[((6.5,3.25),(60.,60.)),((60.,3.25),(350.,101.)),((6.5,60.),(60.,101.))]
def solve_tree(a):
    global lp
    if lp is None: lp=LP()
    T,mode,gap,tl,maxn,rg=a; HU=REG[rg]; cutoff=UB*(1-gap); Ts=set(T); small=np.array([np.sqrt((max(HU[1])-8.76)/Kmax[e]) for e in range(E)]); bx=boxes(T,mode,HU,small)
    if bx is None: return a,1e9,0,0
    l,u=bx; H=[(0.,0,l,u,[])]; n=0; c=1; t0=time.time()
    while H:
        lb,_,l,u,cuts=heapq.heappop(H)
        if n>=maxn or time.time()-t0>tl: return a,lb,n,len(H)+1
        n+=1; v,x,cu=lp.solve(l,u,cuts,cutoff,tree=Ts); v=max(v,lb)
        if v>=cutoff: continue
        if x is None: return a,lb,n,len(H)+1
        # branching: largest violation
        best=(-1.,None)
        for e in range(E):
            D=x[hi[e]]-x[hj[e]]; q=x[e]
            if u[e]-l[e]<1e-9: continue
            if e in Ts:
                if l[e]<0<u[e]: sc=A[e]*abs(q)**(2*b)*max(abs(D),1e-3)**-b+5-(x[P.n+e]-FL[e]); pt=0.
                else: sg=1 if l[e]>=0 else -1; sc=max(FL[e],A[e]*(q*q/max(sg*D,1e-9))**b)-x[P.n+e]; sc=max(sc,20*max(0.,sg*D-Kmax[e]*q*q)); pt=min(max(q,l[e]+.2*(u[e]-l[e])),u[e]-.2*(u[e]-l[e]))
            else:
                qt=np.sign(D)*np.sqrt(abs(D)/Kmax[e]); sc=abs(q-qt)*300.; pt=0. if l[e]<0<u[e] else min(max((q+qt)/2,l[e]+.2*(u[e]-l[e])),u[e]-.2*(u[e]-l[e]))
            if sc>best[0]: best=(sc,(e,pt))
        pg=10*1.02*(x[30]*(x[28]-6.5)+x[31]*(x[29]-3.25))-10*x[38]
        if pg>best[0]:
            w=[(u[14+i]-l[14+i])*(u[16+i]-l[16+i]) for i in (0,1)]; i=int(np.argmax(w)); r=[(u[14+i]-l[14+i])/2.5,(u[16+i]-l[16+i])/25.]; t=14+i if r[0]>=r[1] else 16+i; vv=x[30+i] if t<16 else x[28+i]; best=(pg,(t,min(max(vv,l[t]+.2*(u[t]-l[t])),u[t]-.2*(u[t]-l[t]))))
        if best[1] is None: return a,lb,n,len(H)+1
        e,pt=best[1]; keep=cu[-60:]
        for sd in (0,1):
            l2,u2=l.copy(),u.copy()
            if sd==0: u2[e]=pt
            else: l2[e]=pt
            heapq.heappush(H,(v,c,l2,u2,[cc for cc in keep if e>=E or cc[0]!=e])); c+=1
    return a,1e9,n,0
if __name__=='__main__':
    gap=float(sys.argv[1]); npr=int(sys.argv[2]); tl=float(sys.argv[3]); RG=[int(c) for c in sys.argv[4]]; TR=trees(); t0=time.time(); print('structures',len(TR),{m:sum(1 for t in TR if t[1]==m) for m in ('cap','zero','both')},'demands',dem,flush=True); left=[]; tot=0
    with Pool(npr) as pool:
        for i,(a,lb,n,o) in enumerate(pool.imap_unordered(solve_tree,[(T,m,gap,tl,10**7,rg) for rg in RG for T,m in TR],chunksize=4)):
            tot+=n
            if o: left.append((lb,a[0],a[1],a[5],n,o))
            if i%2000==1999: print(i+1,'nodes',tot,'left',len(left),'%.0fs'%(time.time()-t0),flush=True)
    left.sort(); print('END structures',len(TR),'nodes',tot,'unresolved',len(left),'cutoff %.5f'%(UB*(1-gap)),'%.0fs'%(time.time()-t0)); [print(q) for q in left[:8]]; import pickle; pickle.dump(left,open('runs/op/wdn_left.pkl','wb'))
