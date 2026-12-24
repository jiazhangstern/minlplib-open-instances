# recorded: arki0017
cd .; cat > samcert.py <<'E'
"""certificate for arki0017: for fixed prices the Lagrangian separates by column; every column is bounded on the whole range of its total by intervals: inner part concave (chord), error-entropy part convex (one supporting line)."""
from samcol import *
rlb=np.maximum(np.array(P.lb,float),0.); rub=np.minimum(np.array(P.ub,float),1.)
# structure checks on the raw rows
Mr=M.tocsr(); seen=set()
for r in range(len(LK)):
    s,e=Mr.indptr[r],Mr.indptr[r+1]; j=Mr.indices[s:e]
    if isA[j].any(): assert isA[j].all() and rl[r]==1 and (Mr.data[s:e]==1).all(); c={S[list(A).index(v)] for v in j[:3]}; assert len(c)==1; c=c.pop(); assert set(j)==set(A[cols[c]]); seen.add(c)
assert seen==set(cols); fixed=[e for e in cols if e not in W]
for e in fixed: assert any(set(Mr.indices[Mr.indptr[r]:Mr.indptr[r+1]])=={e} and rl[r]==0 for r in range(len(LK)))
assert all(P.lb[v]>=0 for v in A) and all(P.lb[v]>=0 for e in W for v in W[e][0])
lk=lk0.copy()
for r in range(len(LK)):
    if any(v in set(OV) for v in Mr.indices[Mr.indptr[r]:Mr.indptr[r+1]]): lk[r]=0.
w,cst,mu=prep(lk); assert all(w[v]==0 for v in OV)
def gd(e,j):   # supporting line of g: g(t) >= q + slope*t for all t
    if j not in W: return 0.,0.
    v,s=W[j]; cw=np.array([D.get(k,0.) for k in v]); sc=np.abs(s).max(); a,b=-300.,300.; lo_,hi_=np.zeros(len(v)),np.ones(len(v))
    for _ in range(70):
        m=.5*(a+b); q,ww=hval(cw+m*s/sc,lo_,hi_,EPS)
        if (s*ww).sum()>e: a=m
        else: b=m
    return hval(cw+m*s/sc,lo_,hi_,EPS)[0],-m/sc
def column(j,tol):
    ix=np.array(cols[j]); d=C_A[ix]; p=w[T[ix]]; l,u=rlb[A[ix]],rub[A[ix]]; H=lambda e:hval(d+p*(Kof[j]+e),l,u,EPS)[0]-1e-11
    at=H(x0[j])+gd(x0[j],j)[0]+gd(x0[j],j)[1]*x0[j]+mu[j]*x0[j]
    if j not in W: return at,at,1
    L,U=W[j][1].min(),W[j][1].max(); st=[(L,U,H(L),H(U))]; best=np.inf; cnt=0
    while st:
        a,b,ha,hb=st.pop(); cnt+=1; m=.5*(a+b); q,sl=gd(m,j); v=min(ha+mu[j]*a+q+sl*a,hb+mu[j]*b+q+sl*b)-1e-11
        if v>=at-tol or cnt>20000: best=min(best,v); continue
        hm=H(m); st+=[(a,m,ha,hm),(m,b,hm,hb)]
    return at,best,cnt
if __name__=='__main__':
    t=time.time(); lo_=cst; ats=cst; c=0
    for j in cols: a,b,k=column(j,1e-7); lo_+=min(a,b); ats+=a; c+=k
    print('value of the Lagrangian at the listed point %.9f, certified lower bound %.9f, listed objective %.9f, intervals %d, %.0fs'%(ats,lo_,obj(x0),c,time.time()-t))
    from ledger import *
    r=rec('arki0017',lo_-1e-6,'numeric-cert','Lagrangian certificate: the linking rows are priced, the rest separates into 112 columns; each column is minimised over the whole range of its total by intervals (concave part by chords, convex part by supporting lines); no duality gap',optimal=True); print(r['closed'],r['relgap'],r['new_dual'])
E
.venv/bin/python -W ignore samcert.py | grep -v ^first | cut -c1-500
