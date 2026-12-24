from samdual import *
from numba import njit
x0,lam=mult(); lk0=lam[LK].copy(); isT=np.zeros(n,bool); isT[T]=1; isS=np.zeros(n,bool); isS[S]=1; isA=np.zeros(n,bool); isA[A]=1; isw=np.zeros(n,bool); isw[J]=1; isw[A]=0
Z=[j for j in range(n) if not(isT[j] or isS[j] or isA[j] or isw[j])]; Kof=dict(zip(S,K)); z2e={}
rows=[]; W={}   # coupling rows ; W[e]=(vars,support)
for r in range(len(LK)):
    j=M.indices[M.indptr[r]:M.indptr[r+1]]; c=M.data[M.indptr[r]:M.indptr[r+1]]; nT=isT[j].sum(); nS=isS[j].sum(); nZ=sum(1 for v in j if v in set(Z)) if len(j)<900 else 0
    if isw[j].any() and nS==1: e=j[isS[j]][0]; ce=c[isS[j]][0]; W[e]=(j[isw[j]],-c[isw[j]]/ce); assert rl[r]==0
    elif nS==1 and len(j)==2 and nT==0: e=j[isS[j]][0]; z=[v for v in j if v!=e][0]; z2e[z]=e; assert abs(rl[r]-Kof[e])<1e-9,(rl[r],Kof[e])
    elif nT: 
        zz=[v for v in j if not isT[v] and not isS[v]]
        if len(zz)==1 and set(j[isT[j]])==set(T[S==z2e.get(zz[0],-1)]) if z2e else False: continue
        rows.append(r)
for r in range(len(LK)):    # weights sum to one: add the zero-support member
    j=M.indices[M.indptr[r]:M.indptr[r+1]]
    if len(j) and isw[j].all():
        assert rl[r]==1 and (M.data[M.indptr[r]:M.indptr[r+1]]==1).all(); h=[e for e in W if set(W[e][0])<=set(j)]; assert len(h)==1; e=h[0]; W[e]=(j,np.array([dict(zip(W[e][0],W[e][1])).get(v,0.) for v in j]))
assert sorted(v for e in W for v in W[e][0])==sorted(v for v in J if v not in set(A))
# drop the column-sum rows (implied by sum a =1)
keep=[]
for r in rows:
    j=M.indices[M.indptr[r]:M.indptr[r+1]]; zz=[v for v in j if not isT[v] and not isS[v]]
    if len(zz)==1 and set(j[isT[j]])==set(T[S==z2e.get(zz[0],-1)]): continue
    keep.append(r)
CR=np.array(keep); OV=[v for v in Z if v not in z2e]
print('other variables',[(v,lb[v],ub[v],int((M[:,v]!=0).sum())) for v in OV][:12]) if __name__=='__main__' else None

@njit(cache=True)
def hval(d,lo,hi,eps,it=80):
    """max over nu of nu + sum min_{a in [lo,hi]} a log(a+eps)+(d-nu)a : any nu gives a valid lower bound. returns value and a"""
    n=len(d); a=np.empty(n); l=-60.; u=60.
    dm=1e300
    for i in range(n): dm=min(dm,d[i])
    l=dm-12.; u=dm+3.
    for k in range(it):
        nu=.5*(l+u); s=0.
        for i in range(n):
            t=nu-d[i]  # log(a+eps)+a/(a+eps)=t
            if t<=np.log(lo[i]+eps)+lo[i]/(lo[i]+eps): a[i]=lo[i]
            elif t>=np.log(hi[i]+eps)+hi[i]/(hi[i]+eps): a[i]=hi[i]
            else:
                y=max(np.exp(t-1.),eps*1.0000001) if t>-7 else eps*1.0001; y=min(max(y,lo[i]+eps),hi[i]+eps)
                for q in range(40):
                    g=np.log(y)+(y-eps)/y-t; y2=y-g/(1/y+eps/y/y)
                    if y2<=eps*.5: y2=.5*(y+eps)
                    if abs(y2-y)<1e-15*y: y=y2; break
                    y=y2
                a[i]=min(max(y-eps,lo[i]),hi[i])
            s+=a[i]
        if s>1: u=nu
        else: l=nu
        if u-l<1e-13: break
    v=nu
    for i in range(n): v+=a[i]*np.log(a[i]+eps)+(d[i]-nu)*a[i]
    return v,a
def gval(e,j):
    if j not in W or len(W[j][0])==0: return 0.,None
    v,s=W[j]; cw=np.array([D.get(k,0.) for k in v])   # min sum w log(w+eps)+cw w, sum w=1, sum s w = e  -> dual in theta
    lo_,hi_=np.zeros(len(v)),np.ones(len(v)); sc=np.abs(s).max(); f=lambda th: hval(cw+th*s/sc,lo_,hi_,EPS)
    a,b=-300.,300.
    for _ in range(70):
        m=.5*(a+b); q,w=f(m)
        if (s*w).sum()>e: a=m
        else: b=m
    return f(m)[0]-m*e/sc,w
cols={}
for i in range(len(A)): cols.setdefault(S[i],[]).append(i)
Mc=M.tocsc()
def prep(lk):
    l=np.zeros(len(LK)); l[CR]=lk[CR]; w=np.asarray(M.T@l).ravel(); cst=-(l*rl).sum()+const; mu={e:w[e] for e in cols}
    for z,e in z2e.items(): mu[e]+=w[z]; cst+=w[z]*Kof[e]     # Z = K + e
    for v in OV:
        if abs(w[v])>0: q=[w[v]*b for b in (lb[v],ub[v])]; cst+=min(q) if np.isfinite(q).all() else (0. if abs(w[v])<1e-7 else -np.inf)
    return w,cst,mu
def colf(e,j,w,mu):
    ix=np.array(cols[j]); Y=Kof[j]+e; v,a=hval(C_A[ix]+w[T[ix]]*Y,lb[A[ix]],ub[A[ix]],EPS); g,_=gval(e,j); return v+g+mu[j]*e
C_A=np.array([D[j] for j in A])
if __name__=='__main__':
    print('coupling rows',len(CR),'columns',len(cols),'supports',len(W)); w,cst,mu=prep(lk0); X1=x0; tot=cst; bad=[]; t=time.time()
    for j in cols:
        at=colf(X1[j],j,w,mu); l,u=lb[j],ub[j]; G=np.linspace(l,u,61) if u>l else np.array([l]); v=np.array([colf(e,j,w,mu) for e in G]); k=v.argmin(); tot+=min(at,v.min())
        if v.min()<at-1e-7: bad.append((j,round(X1[j],3),round(G[k],3),round(l,2),round(u,2),float(at-v.min())))
    a0=cst+sum(colf(X1[j],j,w,mu) for j in cols); print('Lagrangian value at the listed point',a0,'listed',obj(X1)); print('bound estimate (grid) %.6f'%tot,'columns with a better total elsewhere',len(bad),'%.0fs'%(time.time()-t)); print(sorted(bad,key=lambda b:-b[-1])[:12])
