"""waterno2_T lower bound: mixed-integer LP over tank levels a,b,c and station flows. Per hour and station one piece (pump choice, box in flow x level difference) or off;
on a piece the shifted power F=P-e*Q*x-L*Q^2 is replaced by the lower convex hull (planes from a grid, shifted below a finer grid). args via env: T seconds threads"""
import sys,time,os,pickle; from wn2f import *; from scipy.spatial import ConvexHull; import highspy
INF=highspy.kHighsInf; E=float(os.environ.get('ESH','1.3')); LK={1:4*E,2:61/12*E,3:69/8*E}
XR={1:(2.,5.),2:(-2.5,3.),3:(-3.,3.5)}
QR={}
for k in CFG:
    for cfg in CFG[k]:
        if k==2: QR[k,cfg]=(cfg[0]*.25+cfg[1]*.4,min(2.4,cfg[0]*.5+cfg[1]*.7))
        else: c='A' if k==1 else 'D'; QR[k,cfg]=(cfg[0]*CL[c]['q'][0],min({1:2.4,3:1.16}[k],cfg[0]*CL[c]['q'][1]))
def Fk(k,cfg,Q,x,tol=0.):
    p,v=P(k,cfg,Q,x,tol); return p-E*Q*x-LK[k]*Q*Q,v
LIB={}
class Piece:
    def __init__(s,k,cfg,box):
        s.k,s.cfg,s.box=k,cfg,box; q0,q1,x0,x1=box; n=31; s.ok=False
        nq=sum(cfg); 
        def ev(Q,X,t): F,v=Fk(k,cfg,Q,X,t); return Q,X,F,v
        def grid(n,t): Q,X=np.meshgrid(np.linspace(q0,q1,n),np.linspace(x0,x1,n),indexing='ij'); return ev(Q.ravel(),X.ravel(),t)
        tol=4*(q1-q0)/(n-1)/nq+.015*(x1-x0)/(n-1)+1e-4; Q,X,F,v=grid(n,tol); m=(v<=0).reshape(n,n)
        Q2,X2,F2,v2=grid(3*n-2 if k!=2 or 0 in cfg else 2*n-1,0.); r=np.random.default_rng(1); N=8000 if k!=2 or 0 in cfg else 5000; Q3,X3,F3,v3=ev(r.uniform(q0,q1,N),r.uniform(x0,x1,N),0.); Q2,X2,F2,v2=np.r_[Q2,Q3],np.r_[X2,X3],np.r_[F2,F3],np.r_[v2,v3]; g=v2<=1e-9
        if not m.any() and not g.any(): return
        d=m.copy(); 
        for _ in range(2):
            e=d.copy(); e[1:]|=d[:-1]; e[:-1]|=d[1:]; e[:,1:]|=d[:,:-1]; e[:,:-1]|=d[:,1:]; e[1:,1:]|=d[:-1,:-1]; e[:-1,:-1]|=d[1:,1:]; e[1:,:-1]|=d[:-1,1:]; e[:-1,1:]|=d[1:,:-1]; d=e
            break
        if not d.any(): j=np.argmin(np.where(g,0,1)); d=np.zeros((n,n),bool); i=int(round((Q2[j]-q0)/max(q1-q0,1e-12)*(n-1))),int(round((X2[j]-x0)/max(x1-x0,1e-12)*(n-1))); d[max(i[0]-1,0):i[0]+2,max(i[1]-1,0):i[1]+2]=True
        d=d.ravel()&(F<1e5)&(v<=tol); Q,X,F=Q[d],X[d],F[d]; sq,sx=max(q1-q0,1e-9),max(x1-x0,1e-9); U=np.c_[(Q-q0)/sq,(X-x0)/sx]
        try: h=ConvexHull(U); s.edges=np.unique(np.round(h.equations,12),axis=0)      # n.u + c <= 0
        except Exception: s.edges=np.array([[1.,0,-U[:,0].max()],[-1.,0,U[:,0].min()],[0,1.,-U[:,1].max()],[0,-1.,U[:,1].min()]])
        s.edges[:,2]-=1e-7
        # lower hull planes
        lo,hi=F.min(),F.max(); sf=max(hi-lo,1e-6); pts=np.c_[np.r_[U,U],np.r_[(F-lo)/sf,np.full(len(F),3.)]]
        h=ConvexHull(pts); q=h.equations; q=q[q[:,2]<-1e-7]; pl=np.c_[-q[:,0]/q[:,2],-q[:,1]/q[:,2],-q[:,3]/q[:,2]]; pl=np.unique(np.round(pl,10),axis=0)      # f>=pl.u
        U2=np.c_[(Q2[g]-q0)/sq,(X2[g]-x0)/sx,np.ones(g.sum())]; f2=(F2[g]-lo)/sf
        if g.any():
            sl=np.full(len(pl),INF); at=np.zeros((len(pl),2)); em=np.full(len(s.edges),-INF); ea=np.zeros((len(s.edges),2)); ext=[INF,-INF,INF,-INF]
            def chk(U_,f_):
                for i in range(0,len(U_),4000):
                    W_=U_[i:i+4000]; E_=s.edges@W_.T; j=E_.argmax(1); v_=E_[np.arange(len(em)),j]; m_=v_>em; em[m_]=v_[m_]; ea[m_]=W_[j[m_],:2]      # feasible points outside the region: edges are moved out too
                    ext[0],ext[1],ext[2],ext[3]=min(ext[0],W_[:,0].min()),max(ext[1],W_[:,0].max()),min(ext[2],W_[:,1].min()),max(ext[3],W_[:,1].max())
                    D_=f_[None,i:i+4000]-pl@U_[i:i+4000].T; j=D_.argmin(1); v_=D_[np.arange(len(pl)),j]; m_=v_<sl; sl[m_]=v_[m_]; at[m_]=U_[i:i+4000][j[m_],:2]
            chk(U2,f2); N2=30000 if k==2 and 0 not in cfg else 20000
            for rad in (None,.03,.01,.003,.001):                                            # random points, then closer and closer around the worst ones
                if rad is None: V=r.random((N2,2))
                else: V=np.repeat(np.r_[at[np.argsort(sl)[:60]],ea[np.argsort(-em)[:40]]],100,axis=0); V=np.clip(V+rad*r.normal(size=V.shape),0,1)
                _,_,f_,v_=ev(q0+V[:,0]*sq,x0+V[:,1]*sx,0.); ok=(v_<=0)&(f_<1e5)
                if ok.any(): chk(np.c_[V[ok],np.ones(ok.sum())],(f_[ok]-lo)/sf)
            pl[:,2]+=np.minimum(sl,0)*1.15-1e-6
            s.eshift=float(np.maximum(em,0).max()); s.edges[:,2]-=np.maximum(em,0)*1.3+np.where(em>0,2e-4,0.); Q=np.r_[Q,q0+sq*(ext[0]-.3*max(U[:,0].min()-ext[0],0)),q0+sq*(ext[1]+.3*max(ext[1]-U[:,0].max(),0))]; X=np.r_[X,x0+sx*(ext[2]-.3*max(U[:,1].min()-ext[2],0)),x0+sx*(ext[3]+.3*max(ext[3]-U[:,1].max(),0))]
        # back to Q,x: F >= A Q + B x + C ;  edges  A Q + B x + C <= 0
        s.pl=np.c_[pl[:,0]*sf/sq,pl[:,1]*sf/sx,lo+sf*(pl[:,2]-pl[:,0]*q0/sq-pl[:,1]*x0/sx)]
        ed=s.edges; s.ed=np.c_[ed[:,0]/sq,ed[:,1]/sx,ed[:,2]-ed[:,0]*q0/sq-ed[:,1]*x0/sx]; nr=np.maximum(np.hypot(s.ed[:,0],s.ed[:,1]),1e-9); s.ed/=nr[:,None]; s.ok=True; s.shift=float((-np.minimum(sl,0)*sf).max()) if g.any() else 0.
        s.lo=float(F.min())-1e-6; s.rq=(max(q0,Q.min()-1e-9),min(q1,Q.max()+1e-9)); s.rx=(max(x0,X.min()-1e-9),min(x1,X.max()+1e-9))
    def env(s,Q,x): return float((s.pl@np.array([Q,x,1.])).max())
def piece(k,cfg,box):
    key=(k,cfg,tuple(round(b,9) for b in box))
    if key not in LIB: LIB[key]=Piece(k,cfg,key[2])
    return LIB[key]
