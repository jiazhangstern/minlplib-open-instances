"""Certificate for ex8_3_7 / ex8_3_8 on a box of outlet levels a_k in [l_k,h_k] (k=1..5), valid for every network of five tanks (recycles, bypasses, split feed).
Per unit of feed: V_0, tank values V_k(a,b)=sum_m (v_m+s_m (a-c_k)) b^m (m<=2, convex in b), and for every outlet y=(a,b) a slope vector p(y), bilinear between grid corners.
 E: V_i(x)-V_k(y)-p(y).(x-y) >= -eps_k for every stream x (other tanks, feed);  rate: p(y).r(y) <= cost(y)+nu_k;  product: V_k >= g.
Summing over all streams with the tank balances F(y-x)=V r(y):  value <= V_0 + 10 sum eps_k + 100 sum nu_k + eps_g   (tank flow <= 1000 and volume <= 10000 for a feed of 100, limits of the model)."""
from phi import table
import numpy as np, highspy, scipy.sparse as sp; inf=highspy.kHighsInf
TH=1.2326191910851847; C3=3.25611909225894
class Prob:
    def __init__(s,nm,fac=1e-4):
        s.nm=nm; s.phi=table(.5 if nm==7 else 1.)
        if nm==7: s.g=.5; s.th=TH*(1+.9*fac); s.co=(.6*s.th,0.); s.lim=.6*s.th       # maximise b_out-th*d_out: cost .6 th a V; closed when V_0 <= .6 th
        else: s.g=1.; s.co=(0.,-.6); s.lim=C3*(1+.9*fac)                              # maximise c_out: gain .6 b V, product must have a=.3 (multiplier lam)
    def bmax(s,l): return float(np.interp(l,*s.phi))           # phi.py: plug-flow curve, a limit for every network
    def path(s,A):
        o=[]; pa=6.;b=0.
        for a in A:
            R=a*a+.6*a; t=max(pa-a,0)/max(R,1e-9); r=b+t*s.g*a*a; b=2*r/(1+.6*t+np.sqrt((1+.6*t)**2+.4*t*r)); o.append(b); pa=a
        return np.array(o)
class Rows:
    def __init__(s): s.i=[];s.j=[];s.v=[];s.lo=[];s.n=0
    def add(s,cols,vals,lo):     # arrays: rows x terms, meaning sum >= lo
        cols=np.asarray(cols);vals=np.asarray(vals,float); m,t=cols.shape; s.i.append(np.repeat(np.arange(s.n,s.n+m),t)); s.j.append(cols.ravel()); s.v.append(vals.ravel()); s.lo.append(np.broadcast_to(lo,m).astype(float)); s.n+=m
    def mat(s,n): M=sp.csr_matrix((np.concatenate(s.v),(np.concatenate(s.i),np.concatenate(s.j))),(s.n,n)); M.eliminate_zeros(); return M,np.concatenate(s.lo)
def box(P,l,h,bl=None,bh=None,nb=12,rounds=8,stop=None,full=False,pw=None,cert=False):
    l=np.asarray(l,float);h=np.asarray(h,float); c=(l+h)/2; ha=h-l; pw=1.5 if pw is None else pw; pw=np.broadcast_to(np.asarray(pw,float),5); A=np.array([l,h]).T; g=P.g; ca,cb=P.co; Bm=np.array([P.bmax(x) for x in l]); Bl=np.zeros(5) if bl is None else np.asarray(bl,float); Bm=Bm if bh is None else np.minimum(Bm,bh); pc=P.path(c); pc=np.clip(pc,Bl+.02*(Bm-Bl),Bl+.98*(Bm-Bl)); tt=np.linspace(-1,1,nb+1); B=np.array([pc[k]+np.where(tt<0,Bl[k]-pc[k],Bm[k]-pc[k])*abs(tt)**pw[k] for k in range(5)]); B[:,0]=Bl; B[:,-1]=Bm; hb=np.diff(B,axis=1); nq=nb+1; path=pc
    iv=lambda k,m:1+6*np.asarray(k)+m; is_=lambda k,m:4+6*np.asarray(k)+m; ie=31; iu=36; ig=41; il=42; pa=lambda k,e,q:43+((np.asarray(k)*2+e)*nq+q); o1=43+10*nq; pb=lambda k,e,q:o1+((np.asarray(k)*2+e)*nq+q); o2=o1+10*nq; ra=lambda k,q:o2+k*nb+q; rb=lambda k,q:o2+5*nb+k*nb+q; ta=lambda k,q:o2+10*nb+k*nb+q; tb=lambda k,q:o2+15*nb+k*nb+q; o3=o2+20*nb; Rq=lambda k,q:o3+k*nq+q; Sq=lambda k,q:o3+5*nq+k*nq+q; n=o3+10*nq
    lb=np.full(n,-60.);ub=np.full(n,60.); co=np.zeros(n); co[0]=1; lb[ie:ig+1]=0;  co[ie:ie+5]=10; co[iu:iu+5]=100; co[ig]=1; lb[o2:]=0; ub[ie:ig]=inf; ub[ig]=1.
    if P.nm==7: lb[il]=ub[il]=0.
    if min(h)>5.999: pass
    R=Rows(); q=np.arange(nb); Q=np.arange(nq); one=np.ones(nb)
    for k in range(5):
        a=A[k]; al=a-c[k]
        for e in (0,1): R.add([[iv(k,2),is_(k,2)]],[[1.,al[e]]],0.)                                # convex in b
        for d in (0,1): R.add(np.c_[ra(k,q),pa(k,1,q+d),pa(k,0,q+d)],np.c_[one,-ha[k]/4*one,ha[k]/4*one],0.)
        for e in (0,1): R.add(np.c_[rb(k,q),pb(k,e,q+1),pb(k,e,q),0*q+iv(k,2),0*q+is_(k,2)],np.c_[one,-hb[k]/4,hb[k]/4,hb[k]**2/4,hb[k]**2/4*al[e]],0.)
        for e in (0,1):
            for d in (0,1):
                z=ha[k]/8                                                                          # h_a^2/8 * (-f_aa)
                R.add(np.c_[ta(k,q),pa(k,1,q+d),pa(k,0,q+d),pb(k,1,q+d),pb(k,0,q+d),pa(k,e,q+d),pb(k,e,q+d)],np.c_[one,-z*2*(2*a[e]+.6)*one,z*2*(2*a[e]+.6)*one,z*4*g*a[e]*one,-z*4*g*a[e]*one,-z*ha[k]*2*one,z*ha[k]*2*g*one],0.)
                bb=B[k][q+d]; z=hb[k]/8; R.add(np.c_[tb(k,q),pb(k,e,q+1),pb(k,e,q),pb(k,e,q+d)],np.c_[one,-z*2*(.6+.2*bb),z*2*(.6+.2*bb),-z*hb[k]*.2],0.)
        for d in (0,1):
            R.add(np.c_[Rq(k,q+d),ra(k,q),rb(k,q)],np.c_[one,-one,-one],0.); R.add(np.c_[Sq(k,q+d),ta(k,q),tb(k,q)],np.c_[one,-one,-one],0.)
        for e in (0,1):                                                                            # rate at the corners
            b=B[k]; r1=-(a[e]**2+.6*a[e]); r2=g*a[e]**2-.6*b-.1*b*b; o=np.ones(nq); R.add(np.c_[pa(k,e,Q),pb(k,e,Q),Sq(k,Q),0*Q+iu+k],np.c_[-r1*o,-r2,-o,o],-(ca*a[e]+cb*b))
    # stream rows: corner (k,e,q), source (i,f) at b=beta
    def Erow(k,e,q,i,f,be):
        k,e,q,i,f=map(np.asarray,(k,e,q,i,f)); a=A[k,e]; b=B[k,q]; al=a-c[k]; ai=A[i,f]; ali=ai-c[i]; o=np.ones(len(k))
        return np.c_[iv(i,0),iv(i,1),iv(i,2),is_(i,0),is_(i,1),is_(i,2),iv(k,0),iv(k,1),iv(k,2),is_(k,0),is_(k,1),is_(k,2),pa(k,e,q),pb(k,e,q),Rq(k,q),ie+k],np.c_[o,be,be**2,ali,ali*be,ali*be**2,-o,-b,-b*b,-al,-al*b,-al*b*b,-(ai-a),-(be-b),-o,o]
    K,E,QQ,I,Fz=[z.ravel() for z in np.meshgrid(range(5),(0,1),Q,range(5),(0,1),indexing='ij')]; m=K!=I; K,E,QQ,I,Fz=K[m],E[m],QQ[m],I[m],Fz[m]
    R.add(*Erow(K,E,QQ,I,Fz,np.minimum(np.asarray(path)[I],Bm[I])),0.)
    k,e,q_=[z.ravel() for z in np.meshgrid(range(5),(0,1),Q,indexing='ij')]; a=A[k,e]; b=B[k,q_]; al=a-c[k]; o=np.ones(len(k))
    R.add(np.c_[0*k,iv(k,0),iv(k,1),iv(k,2),is_(k,0),is_(k,1),is_(k,2),pa(k,e,q_),pb(k,e,q_),Rq(k,q_),ie+k],np.c_[o,-o,-b,-b*b,-al,-al*b,-al*b*b,-(6-a),b,-o,o],0.)
    def Grow(k,e,be): a=A[k,e]; al=a-c[k]; o=np.ones(len(k)); return np.c_[iv(k,0),iv(k,1),iv(k,2),is_(k,0),is_(k,1),is_(k,2),0*k+il,0*k+ig],np.c_[o,be,be**2,al,al*be,al*be**2,(a-.3 if P.nm==8 else 0*a),o],(be if P.nm==7 else 0*be)
    gk,ge=[z.ravel() for z in np.meshgrid(range(5),(0,1),indexing='ij')]
    for fr in (0,.5,1): z=Grow(gk,ge,Bl[gk]+fr*(Bm-Bl)[gk]); R.add(*z)
    M,lo=R.mat(n); H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('time_limit',900.); H.setOptionValue('primal_feasibility_tolerance',1e-9); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=R.n; lp.col_cost_=co; lp.col_lower_=lb; lp.col_upper_=ub; lp.row_lower_=lo; lp.row_upper_=np.full(R.n,inf); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.setOptionValue("presolve","off"); H.passModel(lp); best=inf; bx=None
    for rd in range(rounds):
        H.run(); x=np.array(H.getSolution().col_value); ob=H.getInfo().objective_function_value
        if len(x)!=n or not np.isfinite(x).all(): break
        # exact worst b of every source: quadratic in b, convex
        W=lambda i,f,m:x[iv(i,m)]+(A[i,f]-c[i])*x[is_(i,m)]
        def low(q2,q1,q0,bot,top): z=np.where(q2>1e-14,np.clip(-q1/np.where(q2>1e-14,2*q2,1),bot,top),np.where(q1<0,top,bot)); return z,q0+q1*z+q2*z*z
        a=A[K,E]; b=B[K,QQ]; pa_,pb_=x[pa(K,E,QQ)],x[pb(K,E,QQ)]; Vk=W(K,E,0)+W(K,E,1)*b+W(K,E,2)*b*b; be,val=low(W(I,Fz,2),W(I,Fz,1)-pb_,W(I,Fz,0)-Vk-pa_*(A[I,Fz]-a)+pb_*b,Bl[I],Bm[I]); vE=val-x[Rq(K,QQ)]+x[ie+K]
        gb,gv=low(W(gk,ge,2),W(gk,ge,1)-(1. if P.nm==7 else 0.),W(gk,ge,0)+(x[il]*(A[gk,ge]-.3) if P.nm==8 else 0.),Bl[gk],Bm[gk]); vG=gv+x[ig]
        worst=np.zeros(5); np.maximum.at(worst,K,np.maximum(0,-vE)); act=M@x-lo; tl=max(0,-act.min()) if len(act) else 0.; val=x[0]+10*(x[ie:ie+5].sum()+worst.sum())+100*x[iu:iu+5].sum()+x[ig]+max(0,-vG.min())
        if val<best: best=val; bx=x
        if stop is not None and (best<=stop or ob>stop+1e-7): break
        t=np.nonzero(vE<-1e-9)[0]; tg=np.nonzero(vG<-1e-9)[0]
        if best-ob<2e-6 or (len(t)==0 and len(tg)==0): break
        if len(t): j,v=Erow(K[t],E[t],QQ[t],I[t],Fz[t],be[t]); m_,tt=j.shape; H.addRows(m_,np.zeros(m_),np.full(m_,inf),m_*tt,np.arange(0,m_*tt,tt,dtype=np.int32),j.ravel().astype(np.int32),v.ravel())
        if len(tg): j,v,r=Grow(gk[tg],ge[tg],gb[tg]); m_,tt=j.shape; H.addRows(m_,r.astype(float),np.full(m_,inf),m_*tt,np.arange(0,m_*tt,tt,dtype=np.int32),j.ravel().astype(np.int32),v.ravel())
    return (best,ob,rd,bx,B) if cert else (best,ob,rd,bx) if full else (best,ob,rd)
if __name__=='__main__':
    import time,sys; P=Prob(7); A0=np.array([5.07448618,4.31308439,3.68272766,3.15757315,2.71735458]); bp=[.40548,.72224,.96636,1.15059,1.28517]
    for d in (1e-4,.0125,.025,.1):
        for nb,pw in ((6,2.),(8,2.),(8,2.5),(12,2.)): t=time.time(); r=box(P,A0-d/2,A0+d/2,nb=nb,pw=pw,rounds=14); print('side',d,'cells',nb,pw,'bound - series value %.3e'%(r[0]-.6*P.th),'LP %.3e'%(r[1]-.6*P.th),'rounds',r[2]+1,'%.2fs'%(time.time()-t),'allowed',P.lim-.6*P.th,flush=True)
