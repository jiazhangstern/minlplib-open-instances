"""bayes2 with exact identities: p_k=x_k g_k, sum_k p_k = sum_i E_i - sum o ; optional share products P_ik=a_ik x_k v_i with sum_k P_ik=o_i, p_k=t_k x_k-sum_i P_ik. Same safe bounds as byb.py."""
from byb import *
class Box2(Box):
    def __init__(s,nm,rlt=True):
        super().__init__(nm); s.rlt=rlt; s.AI=s.A[s.I]; s.t=data.c.copy(); s.pk=[(j,k) for j in range(s.m) for k in range(10) if s.AI[j,k]>0] if rlt else []; s.n=40+s.m+len(s.pk); s.c=np.r_[np.zeros(30+s.m),np.ones(10),np.zeros(len(s.pk))]
    def tight(s,l,u,vl,vu,fm,it=4):
        """box tightening including |x_k g_k|<=fm"""
        for _ in range(it):
            if not s.fbbt(l,u,vl,vu,1): return False
            gl,gu=s.grange(vl,vu)
            for k in range(10):
                if gl[k]>1e-9: u[k]=min(u[k],fm/gl[k]*(1+1e-9))
                if gu[k]<-1e-9: u[k]=min(u[k],fm/-gu[k]*(1+1e-9))
                if l[k]>u[k]: return False
                if l[k]>0:                                                      # |g_k|<=fm/l_k: push into the v ranges
                    e=fm/l[k]*(1+1e-9); a=s.AI[:,k]; T=s.t[k]
                    if gl[k]>e or gu[k]<-e: return False
                    lo,hi=T-e-1e-15,T+e+1e-15; mn,mx=(a*vl).sum(),(a*vu).sum()     # lo<=a.v<=hi
                    for j in np.nonzero(a)[0]:
                        r=mn-a[j]*vl[j]; vu[j]=min(vu[j],(hi-r)/a[j]*(1+1e-12)+1e-13*(1+abs(r))/a[j])
                        if np.isfinite(mx): r=mx-a[j]*vu[j] if np.isfinite(vu[j]) else np.inf; vl[j]=max(vl[j],(lo-r)/a[j]-1e-12*(1+abs(r))/a[j])
                    if (vl>vu).any(): return False
        return True
    def rows(s,l,u,vl,vu,xt=None,fm=None):
        m=s.m; V=10; G=10+m; Pk=20+m; W=30+m; Q=40+m; rr=[];rc=[];rv=[];B=[]; AI=s.AI
        def add(d,b):
            i=len(B); 
            for j,c in d: rr.append(i); rc.append(j); rv.append(c)
            B.append(b)
        def eq(d,b): add(d,b); add([(j,-c) for j,c in d],-b)
        for a,lo,hi in s.cons:
            z=[(k,a[k]) for k in range(10) if a[k]]
            if np.isfinite(lo): add(z,lo/s.sx)
            if np.isfinite(hi): add([(j,-c) for j,c in z],-hi/s.sx)
        El=np.maximum((AI*l).sum(1)*(1-1e-13),s.o[s.I]/vu*(1-1e-13)); Eu=np.minimum((AI*u).sum(1)*(1+1e-13),s.o[s.I]/vl*(1+1e-13))
        for j,i in enumerate(s.I):
            a,b,o=El[j],Eu[j],s.o[i]; pts=[b] if a<=0 else [a,b,(a*b)**.5]
            if xt is not None: pts.append(float(min(max(AI[j]@xt,a if a>0 else b*1e-3),b)))
            for e in sorted(set(pts)): c=o/e/e; add([(V+j,1.)]+[(k,c*AI[j,k]*s.sx) for k in range(10) if AI[j,k]],2*o/e)
            if a>0: c=o/(a*b); add([(V+j,-1.)]+[(k,-c*AI[j,k]*s.sx) for k in range(10) if AI[j,k]],-(o/a+o/b)*(1+1e-14)-1e-14)
        for k in range(10): eq([(G+k,1.)]+[(V+j,AI[j,k]/s.sg) for j in range(m) if AI[j,k]],s.t[k]/s.sg)
        gl,gu=s.grange(vl,vu); L,U,GL,GU=l/s.sx,u/s.sx,gl/s.sg,gu/s.sg; q=1/s.sw
        if fm is not None:
            for k in range(10):
                if l[k]>0: e=fm/l[k]*(1+1e-9)/s.sg; GL[k]=max(GL[k],-e); GU[k]=min(GU[k],e)
        for k in range(10):                                                    # p = X G (natural units), W >= 1e4 |p|
            if np.isfinite(GL[k]): add([(Pk+k,1.),(G+k,-L[k]),(k,-GL[k])],-L[k]*GL[k]); add([(Pk+k,-1.),(G+k,U[k]),(k,GL[k])],U[k]*GL[k])
            if np.isfinite(GU[k]): add([(Pk+k,1.),(G+k,-U[k]),(k,-GU[k])],-U[k]*GU[k]); add([(Pk+k,-1.),(G+k,L[k]),(k,GU[k])],L[k]*GU[k])
            add([(W+k,1.),(Pk+k,-q)],0.); add([(W+k,1.),(Pk+k,q)],0.)
        eq([(Pk+k,1.) for k in range(10)]+[(k,-s.t[k]*s.sx) for k in range(10)],-s.o.sum())
        for z,(j,k) in enumerate(s.pk):                                        # P=a x v : McCormick
            a=AI[j,k]; c=a*s.sx; add([(Q+z,1.),(V+j,-a*l[k]),(k,-c*vl[j])],-a*l[k]*vl[j]); add([(Q+z,-1.),(V+j,a*u[k]),(k,c*vl[j])],a*u[k]*vl[j])
            if np.isfinite(vu[j]): add([(Q+z,1.),(V+j,-a*u[k]),(k,-c*vu[j])],-a*u[k]*vu[j]); add([(Q+z,-1.),(V+j,a*l[k]),(k,c*vu[j])],a*l[k]*vu[j])
        if s.rlt:
            for j,i in enumerate(s.I): eq([(Q+z,1.) for z,(jj,k) in enumerate(s.pk) if jj==j],s.o[i])
            for k in range(10): eq([(Pk+k,1.),(k,-s.t[k]*s.sx)]+[(Q+z,1.) for z,(j,kk) in enumerate(s.pk) if kk==k],0.)
        pb=(fm if fm else 1.)*(1+1e-9); lo=np.r_[L,vl,GL,np.full(10,-pb),np.zeros(10),[AI[j,k]*l[k]*vl[j]*(1-1e-14) for j,k in s.pk]]; hi=np.r_[U,vu,GU,np.full(10,pb),np.full(10,pb*q),[min(s.o[s.I[j]],AI[j,k]*u[k]*vu[j]*(1+1e-14)) for j,k in s.pk]]
        import scipy.sparse as sp
        return sp.csr_matrix((rv,(rr,rc)),shape=(len(B),s.n)),np.array(B),lo,hi
    def lp(s,l,u,vl,vu,fm,xt=None):
        import scipy.sparse as sp
        R,B,lo,hi=s.rows(l,u,vl,vu,xt,fm); mx=np.maximum(abs(R).max(1).toarray().ravel(),1e-300); sc=2.**-np.round(np.log2(mx)); R=sp.diags(sc)@R; B=B*sc; R=R.tocsr(); s.cur=(R,B,lo,hi); lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=len(B); lp.col_cost_=s.c; lp.col_lower_=lo; lp.col_upper_=np.where(np.isfinite(hi),hi,highspy.kHighsInf); lp.row_lower_=B; lp.row_upper_=np.full(len(B),highspy.kHighsInf); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=R.indptr; lp.a_matrix_.index_=R.indices; lp.a_matrix_.value_=R.data; s.h.clearSolver(); s.h.passModel(lp); return s.run(s.c)
    def run(s,c):
        s.h.run(); st=s.h.modelStatusToString(s.h.getModelStatus()); R,B,lo,hi=s.cur
        if st=='Optimal': S=s.h.getSolution(); y=np.maximum(np.array(S.row_dual),0); return st,s.safe(R,B,lo,hi,c,y),np.array(S.col_value)
        if st=='Infeasible':
            z=s.h.getDualRay(); y=np.array(z[-1],float) if len(z)>2 else None
            if y is not None and len(y)==len(B):
                for g in (1,-1):
                    yy=np.maximum(g*y,0); m=yy.max()
                    if m>0 and s.safe(R,B,lo,hi,np.zeros(s.n),yy/m)>0: return 'Infeasible',np.inf,None
            return 'Unsure',-np.inf,None
        return st,-np.inf,None
    def safe(s,R,B,lo,hi,c,y):
        eps=2.3e-16; d=c-R.T@y; ed=60*eps*(abs(c)+abs(R).T@y); dl,du=d-ed,d+ed; H=np.where(np.isfinite(hi),hi,1e300); t=np.minimum(np.minimum(dl*lo,du*lo),np.minimum(dl*H,du*H)); return float(y@B+t.sum()-60*eps*(abs(B)@y+abs(t).sum()))
if __name__=='__main__':
    for nm in ('bayes2_20','bayes2_30'):
        for rlt in (False,True):
            s=Box2(nm,rlt); fm=s.f(s.x0)*(1+1e-6); x=s.x0; t=time.time(); print(nm,'products',rlt)
            for w in (10,.1,.01,.001,.0001):
                l=np.maximum(x*(1-w),0); u=np.minimum(x*(1+w)+w*100,1e4); E=s.AI@x; vl=s.o[s.I]/E*(1-min(w,.99)); vu=s.o[s.I]/E*(1+w) if w<5 else np.full(s.m,np.inf); ok=s.tight(l,u,vl,vu,fm); r=s.lp(l,u,vl,vu,fm) if ok else None; print('  half width',w,ok,(r[0],r[1]*s.sw) if r else None,'%.4fs'%(time.time()-t),'x widths',np.round(u-l,2)[:10] if w>1 else ''); t=time.time()
