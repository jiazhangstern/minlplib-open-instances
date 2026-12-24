"""parabol_p: full Shor dual with range constraints (t_j-lo)(hi-t_j)>=0 on r directions, solved per node by a log-det barrier Newton method; every reported value is recomputed exactly from the multipliers."""
import sys; ARGV=sys.argv; sys.argv=['parabn']; exec(open('parabb.py').read().split("\nif __name__=='__main__':")[0]); import scipy.linalg as sl,warnings; warnings.filterwarnings('ignore')
R_=int(ARGV[3]) if len(ARGV)>3 else 8; lt=np.load('runs/parab_lt.npy'); lt=np.maximum(lt,1e-6); D=np.sqrt(lt); g1,G1=np.linalg.eigh(Q0/np.outer(D,D)); A_=(G1[:,:R_]*D[:,None]).T; r_=R_; mu0=1.00428278
F1=1e3; Qs,qs,ks,w1s,w2s=Q0*F1,q0*F1,c00*F1,w1*F1,w2*F1                  # scaled cost
def phi(lam):            # exact min over u in [0,1] of w2 u^2+(w1-lam)u
    p=w1s-lam; u=np.clip(-p/(2*w2s),0,1); return (w2s*u**2+p*u).sum()
def phib(lam,m):         # smoothed version and its minimiser: w2u^2+pu-m log u-m log(1-u)
    p=w1s-lam; u=np.full(N,.5); a=np.zeros(N); b=np.ones(N)
    for _ in range(60):
        g=2*w2s*u+p-m/u+m/(1-u); a=np.where(g<0,u,a); b=np.where(g<0,b,u); H=2*w2s+m/u**2+m/(1-u)**2; n=u-g/H; u=np.where((n>a)&(n<b),n,(a+b)/2)
        if (abs(g)<1e-11*(1+abs(p))).all(): break
    return (w2s*u**2+p*u-m*np.log(u)-m*np.log1p(-u)).sum(),u,1/(2*w2s+m/u**2+m/(1-u)**2)
def parts(lam,sg_,mu,lo,hi): H=Qs+np.diag(lam)+(A_.T*sg_)@A_; return H,qs+L.T@lam+mu*h-A_.T@(sg_*(lo+hi)),ks+c@lam+mu*h0+sg_@(lo*hi)
def exact(lam,sg_,mu,lo,hi):
    sg_=np.maximum(sg_,0); mu=max(mu,0); H,g,k=parts(lam,sg_,mu,lo,hi); e=np.linalg.eigvalsh(H)[0]
    if e<=1e-9: return -np.inf,None
    v=-np.linalg.solve(2*H,g); rs=2*H@v+g; return (k+v@H@v+g@v-(rs@rs)/(4*e)+phi(lam))/F1-1e-10,v
def node(lo,hi,y=None,m0=None,stop=np.inf,mend=2e-7):
    n=N+r_+1
    if y is None: y=np.r_[lt*F1,(np.maximum(-(g1[:R_]+1),0)+.3)*F1,mu0*F1]; m0=1e-1
    m=m0; yc,mc=y.copy(),m; best=-np.inf; bv=None; by=y.copy(); nit=0
    def F(y):
        lam,sg_,mu=y[:N],y[N:N+r_],y[-1]
        if (sg_<=0).any() or mu<=0: return None
        H,g,k=parts(lam,sg_,mu,lo,hi)
        try: C=np.linalg.cholesky(H)
        except np.linalg.LinAlgError: return None
        z=sl.solve_triangular(C,g,lower=True); pb,u,cu=phib(lam,m); return k-z@z/4+pb+m*(2*np.log(np.diag(C)).sum()+np.log(sg_).sum()+np.log(mu)),C,z,u,cu
    while True:
        cur=F(y); assert cur is not None
        for it in range(40):
            f_,C,z,u,cu=cur; lam,sg_,mu=y[:N],y[N:N+r_],y[-1]; v=-.5*sl.solve_triangular(C.T,z,lower=False); t=A_@v
            Jc=np.vstack([np.diag(2*v)+L,((2*t-lo-hi)[:,None])*A_,h[None]]); res=np.r_[v**2+L@v+c-u,(t-lo)*(t-hi),h@v+h0]; Ci=sl.solve_triangular(C,np.eye(N),lower=True); Hi=Ci.T@Ci; E=np.vstack([np.eye(N),A_]); HE=E@Hi@E.T; S=sl.solve_triangular(C,Jc.T,lower=True)
            gr=res.copy(); gr[:N+r_]+=m*np.diag(HE); gr[N:N+r_]+=m/sg_; gr[-1]+=m/mu; Hs=.5*S.T@S; Hs[:N+r_,:N+r_]+=m*HE**2; Hs[range(N),range(N)]+=cu; Hs[range(N,N+r_),range(N,N+r_)]+=m/sg_**2; Hs[-1,-1]+=m/mu**2
            dg=1/np.sqrt(np.diag(Hs)); dy=None
            for reg in (1e-13,1e-10,1e-7,1e-4):
                try: dy=dg*sl.solve(Hs*np.outer(dg,dg)+reg*np.eye(n),gr*dg,assume_a='pos')
                except (np.linalg.LinAlgError,ValueError): continue
                if np.isfinite(dy).all() and gr@dy>0: break
                dy=None
            if dy is None: break
            dec=gr@dy; nit+=1
            if dec<.05*m or dec<1e-10: break
            a=1.
            while a>1e-9:
                nx=F(y+a*dy)
                if nx is not None and nx[0]>=f_+.01*a*dec: break
                a*=.5
            else: break
            y=y+a*dy; cur=nx
        if m>=9e-4: yc,mc=y.copy(),m
        val,vv=exact(y[:N],y[N:N+r_],y[-1],lo,hi)
        if val>best: best,bv,by=val,vv,y.copy()
        if best>stop or m<mend: break
        m*=.12
    return best,bv,by,nit,yc,mc
def job(a):
    lo,hi,y,m,stop=a; res=[]
    for y_,m_ in ((y,m),(None,None)):
        try: res.append(node(lo,hi,y_,m_,stop))
        except (np.linalg.LinAlgError,AssertionError): continue
        if res[-1][0]>stop: break
    res.sort(key=lambda r:r[0])
    if not res or not np.isfinite(res[-1][0]): y0=np.r_[lt*F1,(np.maximum(-(g1[:R_]+1),0)+.3)*F1,mu0*F1]; return -np.inf,np.zeros(N),np.ones(r_),y0,1e-1,-1
    b,v,by,ni,yc,mc=res[-1]
    return b,v,by[N:N+r_],yc,mc,ni
if __name__=='__main__':
    import heapq,multiprocessing as mp; TL=float(ARGV[1]); NW=int(ARGV[2]); z_=np.load('runs/parab_lp.npz'); l,u_=z_['l'],z_['u']; CASE=ARGV[4] if len(ARGV)>4 else 'A'; lo=np.minimum(A_*l,A_*u_).sum(1); hi=np.maximum(A_*l,A_*u_).sum(1); thr=UB*(1-9e-5)
    if CASE=='B': g_=np.load('runs/parab_last.npz'); h0=h0-float(g_['shift']); thr-=float(g_['D'])      # last step on the lower root: terminal row relaxed, cost credit
    print('case',CASE,'threshold',thr,'h0',h0)
    for w in (1e-1,1e-2,1e-3): t1=time.time(); r=job((np.maximum(A_@v0-w,lo),np.minimum(A_@v0+w,hi),None,None,np.inf)); print('box +-%.0e around the listed point: bound'%w,r[0],'rel gap %.1e'%((UB-r[0])/UB),'newton',r[5],'%.2fs'%(time.time()-t1),flush=True)
    t1=time.time(); pr=t1; r=job((lo,hi,None,None,np.inf)); print('root',r[0]); H=[(r[0],0,lo,hi,r[1],r[2],r[3],r[4])]; k=0; nd=1; bad=0; pool=mp.get_context('fork').Pool(NW)
    while H and H[0][0]<thr and time.time()-t1<TL:
        B=[]
        while H and H[0][0]<thr and len(B)<3*NW:
            pv,_,lo,hi,v,sg_,yc,mc=heapq.heappop(H); t=np.clip(A_@v,lo,hi); w=hi-lo; j=int((np.maximum(sg_,1e-3)*np.maximum((t-lo)*(hi-t),.02*w*w)).argmax()); m_=min(max(t[j],lo[j]+.2*w[j]),hi[j]-.2*w[j]); h2=hi.copy(); h2[j]=m_; l2=lo.copy(); l2[j]=m_; B+=[(pv,lo,h2,yc,mc),(pv,l2,hi,yc,mc)]
        for (pv,lo,hi,_,_),(b,v,sg_,yc,mc,ni) in zip(B,pool.map(job,[(a[1],a[2],a[3],a[4],thr) for a in B],chunksize=1)):
            nd+=1; k+=1; bad+=ni<0; b=max(b,pv)
            if b<thr: heapq.heappush(H,(b,k,lo,hi,v,sg_,yc,mc))
        if time.time()-pr>8: pr=time.time(); H and np.savez('runs/parabn_top_%s.npz'%CASE,pv=H[0][0],lo=H[0][2],hi=H[0][3],v=H[0][4],yc=H[0][6],mc=H[0][7]); print('  nodes',nd,'failed',bad,'open',len(H),'bound',H[0][0] if H else thr,'widest box at the bound',np.round((H[0][3]-H[0][2]),3) if H else '','%.0fs'%(pr-t1),flush=True)
    b=min(H[0][0],thr) if H else thr; print('FINAL bound',b,'UB',UB,'rel gap %.2e'%((UB-b)/UB),'nodes',nd,'open',len(H),'%.0fs'%(time.time()-t1))
