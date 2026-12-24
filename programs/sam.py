"""arki0017 (matrix balancing by cross entropy): convex relaxation with product envelopes; error bands of the column totals derived from the support rows"""
from nl import *; import cvxpy as cp, scipy.sparse as sp, time
P=read('arki0017'); X=min((solx(P,q) for q in readsol('arki0017').values()),key=lambda x:objective(P,x) if violation(P,x)<1e-5 else 1e9)
bl=[k for k in range(P.m) if P.con[k] and P.con[k][0]!='n']; LK=[k for k in range(P.m) if k not in set(bl)]
A=[];S=[];K=[];T=[]
for k in bl:
    p=full_poly(P,k); q=[t for t in p if len(t)==2][0]; t=[t[0] for t in p if len(t)==1 and t[0] not in q]; assert p[q]==1 and len(t)==1 and p[(t[0],)]==-1 and P.cl[k]==P.cu[k]==0; A.append(q[0]);S.append(q[1]);K.append(p.get((q[0],),0.));T.append(t[0])
A,S,K,T=map(np.array,(A,S,K,T)); n=P.n; ro=[];co=[];va=[]
for r,k in enumerate(LK):
    for j,c in P.J[k].items():
        if c: ro.append(r);co.append(j);va.append(c)
M=sp.csr_matrix((va,(ro,co)),(len(LK),n)); rl=np.array([P.cl[k] for k in LK],float); ru=np.array([P.cu[k] for k in LK],float); assert np.allclose(rl,ru)
lb=np.array(P.lb,float); ub=np.array(P.ub,float)
# simple interval propagation on the linear rows
for it in range(60):
    ch=0
    for r in range(len(LK)):
        s,e=M.indptr[r],M.indptr[r+1]; j=M.indices[s:e]; c=M.data[s:e]
        if len(j)>400: continue
        a=np.where(c>0,c*lb[j],c*ub[j]); b=np.where(c>0,c*ub[j],c*lb[j]); fa=np.isinf(a).sum(); fb=np.isinf(b).sum(); sa=a[np.isfinite(a)].sum(); sb=b[np.isfinite(b)].sum()
        for i,v in enumerate(j):
            oa=sa-(a[i] if np.isfinite(a[i]) else 0) if fa-(np.isinf(a[i]))==0 else -np.inf; ob=sb-(b[i] if np.isfinite(b[i]) else 0) if fb-(np.isinf(b[i]))==0 else np.inf
            u=(ru[r]-oa)/c[i]; l=(ru[r]-ob)/c[i]
            if c[i]<0: u,l=l,u
            if u<ub[v]-1e-9*max(1,abs(u)): ub[v]=u; ch+=1
            if l>lb[v]+1e-9*max(1,abs(l)): lb[v]=l; ch+=1
    for i in range(len(A)):
        yl,yu=lb[S[i]]+K[i],ub[S[i]]+K[i]
        if np.isfinite(yu) and yl>=0:
            if yu*ub[A[i]]<ub[T[i]]-1e-9: ub[T[i]]=yu*ub[A[i]]; ch+=1
            if yl*lb[A[i]]>lb[T[i]]+1e-9: lb[T[i]]=yl*lb[A[i]]; ch+=1
    if not ch: break
if __name__=='__main__':
    print('rounds',it,'fixed vars',int((ub-lb<1e-9).sum()))
    tot=K+0; js=sorted(set(S)); w=[(ub[j]-lb[j],j) for j in js]; print('free totals',sum(1 for a,_ in w if a>1e-9),'of',len(js)); kk={s:k for s,k in zip(S,K)}
    print('relative band of totals',sorted([round((ub[j]-lb[j])/max(1e-9,kk[j]),3) for j in js],reverse=True)[:40]); print('listed: error/total',sorted([round(abs(X[j])/kk[j],4) for j in js],reverse=True)[:12])
    import collections
    def sup(e):
        if e[0]=='v': return [e[1]]
        return [j for a in e[1:] if isinstance(a,(tuple,list)) for j in sup(a)]
    print('const objective pieces',P.obj[-1])
