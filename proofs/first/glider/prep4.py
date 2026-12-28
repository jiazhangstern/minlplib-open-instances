"""data for gl.cpp (guides the accuracy only, except lam, mu1 which are free numbers >=0): best point of the relaxed problem at step h0, price lam of the end height, price of y_1, quadratic of the defect along the path, numeric forward and backward tables.
prep4.py N h0 OUT GRID DH  (price lam and starting path from curve_N.npz; y_N is free)   (DH: half width of the slice for the shift of the path with h at fixed price)"""
import sys,os; from fb4 import *; import casadi as ca; from loc import model
from scipy.linalg import null_space
os.chdir(os.path.dirname(os.path.abspath(__file__))); N=int(sys.argv[1]); h0=float(sys.argv[2]); m=int(sys.argv[4]) if len(sys.argv)>4 else 295; K=ENV('K',5000.); BEST={100:983842.2578,200:2420803.4572,400:3919914.5622}[N]
def solve(N,h0,z0,lam):
    z,gc,ox,oy,oy1=model(N); zz=z[:-1]; sub=lambda e:ca.substitute(e,z[-1],h0); gc,ox,oy,oy1=[sub(e) for e in (gc,ox,oy,oy1)]; G=ca.vertcat(gc,oy1/1e3)
    S=ca.nlpsol('S','ipopt',{'x':zz,'f':-(ox+lam*(oy-900))/1e6,'g':G},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.max_iter':3000,'ipopt.tol':1e-10,'ipopt.mu_init':1e-6,'ipopt.bound_push':1e-9,'ipopt.bound_frac':1e-9,'ipopt.bound_relax_factor':0}); lb=np.r_[np.full(2*(N-1),-np.inf),np.zeros(N+1)]; ub=np.r_[np.full(2*(N-1),np.inf),np.full(N+1,1.4)]
    r=S(x0=z0,lbx=lb,ubx=ub,lbg=np.zeros(2*N+1),ubg=np.r_[np.zeros(2*N),np.inf],lam_g0=0); w=np.array(r['x']).ravel(); global DU; DU=(np.array(r['lam_x']).ravel(),np.array(r['lam_g']).ravel()); val=-float(r['f'])*1e6; print('nlp',S.stats()['return_status'],val)
    G=ca.vertcat(gc,oy-900,oy1); f=ca.Function('f',[zz],[ox,G,ca.jacobian(ox,zz),ca.jacobian(G,zz)]); act=(w>ub-1e-6)|(w<lb+1e-6); w=np.where(w>ub-1e-6,ub,np.where(w<lb+1e-6,lb,w)); fr=np.where(~act)[0]; y1a=float(np.array(f(w)[1]).ravel()[-1])<1e-2; rows=np.r_[np.arange(2*N),2*N+1] if y1a else np.arange(2*N)
    for it in range(5): o,Gv,go,J=[np.array(v) for v in f(w)]; w[fr]-=np.linalg.lstsq(J[np.ix_(rows,fr)],Gv.ravel()[rows],rcond=None)[0]
    o,Gv,go,J=[np.array(v) for v in f(w)]; mu=np.zeros(2*N+2); mu[2*N]=-lam; mu[rows]=np.linalg.lstsq(J[np.ix_(rows,fr)].T,go.ravel()[fr]+lam*J[2*N,fr],rcond=None)[0]; res=go.ravel()-J.T@mu; val=o[0,0]+lam*Gv.ravel()[2*N]; print('value',val,'x_N',o[0,0],'y_N',900+Gv.ravel()[2*N],'residual',abs(Gv.ravel()[rows]).max(),'dual residual',abs(res[fr]).max(),'lam',lam,'mu1',-mu[-1],'free c',(fr>=2*(N-1)).sum())
    mm=ca.SX.sym('m',2*N+2); H=np.array(ca.Function('H',[zz,mm],[ca.hessian(ox-ca.dot(mm,G),zz)[0]])(w,mu)); ia=np.where(act)[0]; jy=J[2*N+1]; fr=np.arange(len(w)); Z=null_space(J[:2*N]); H0=H.copy()
    for dd in (1.4,1.,.7,.5,.35,.25,.18,.12,.08,.05,.03,.01):
        H=H0.copy(); H[ia,ia]-=2*np.abs(res[ia])/dd; H-=2*max(0,-mu[-1])/(1000*dd/1.4)*np.outer(jy,jy); P=-Z.T@H@Z; ev=np.linalg.eigvalsh(P)
        if ev[0]>30: print('range of the bounds',dd); break
    print('reduced Hessian eigenvalues',ev[:3],ev[-1])
    return w,mu,Z,P,fr,val
cu=np.load('curve_%d.npz'%N); lam=float(cu['lam']); ks=[k for k in cu.files if k!='lam']; zs=cu[min(ks,key=lambda k:abs(float(k)-h0))].copy()
w,mu,Z,P,fr,val=solve(N,h0,zs,lam); mu1=max(0,-mu[-1]); vv=np.c_[w[:2*(N-1)].reshape(-1,2),w[2*(N-1)+1:2*(N-1)+N]]
s=np.array([2/h0*q[:2]+np.array(acc(*q)) for q in vv]); pe=h0/2*mu[:2*N].reshape(N,2)[-1]/SC; se=s[-1]; e=1e-5; gr=np.array([wend(se[0]+e,se[1],h0,1.,0.)[0]-wend(se[0]-e,se[1],h0,1.,0.)[0],wend(se[0],se[1]+e,h0,1.,0.)[0]-wend(se[0],se[1]-e,h0,1.,0.)[0]])/2/e; b=pe@gr/(gr@gr); print('b',b,'mismatch',pe-b*gr)
Pi=np.linalg.inv(P+1e-6*np.eye(len(P))); Mq=np.zeros((N,2,2)); pth=np.zeros((N,2)); fi={j:i for i,j in enumerate(fr)}
for n in range(1,N):
    u,e_,c=vv[n-1]; J=np.zeros((2,len(fr))); d=1e-6
    for k,j in enumerate((2*(n-1),2*(n-1)+1,2*(N-1)+n)):
        if j in fi: q=[u,e_,c]; q1=list(q); q2=list(q); q1[k]+=d; q2[k]-=d; J[:,fi[j]]=(np.array(acc(*q1))-np.array(acc(*q2)))/2/d+(2/h0*np.eye(2)[:,k] if k<2 else 0)
    A=J@Z; Sg=A@Pi@A.T; Mq[n]=np.linalg.inv(Sg+1e-12*np.eye(2)*np.trace(Sg)+1e-14*np.eye(2))/SC; pth[n]=s[n-1]
print('defect quadratics: eigenvalues at n=1,N/2,N-1',[np.linalg.eigvalsh(Mq[n]).round(1).tolist() for n in (1,N//2,N-1)])
t0=time.time(); x,V,F=run(N,h0,lam,b,K,m); cst=(h0*VF[0]+lam*(h0*VF[1]+100.))/SC; Fa=np.zeros((N,m,m),np.float32); Va=np.zeros((N,m,m),np.float32)
for n in range(1,N): Fa[n]=np.maximum(F[n],-1e9)+cst; Va[n]=np.maximum(V[n],-1e9)
gp=np.array([ipc(Fa[n].astype(np.float64),x[-1],*pth[n])+ipc(Va[n].astype(np.float64),x[-1],*pth[n])-val/SC for n in range(1,N)]); print('F+V-value on the path before the calibration: max %.3f min %.3f'%(gp.max(),gp.min()))
for n in range(1,N): Fa[n]-=np.float32(np.clip(gp[n-1],-20,20))      # calibrate: F+V equals the value on the path
import lip; lip.limit(Fa,Va,val/SC,x[-1])
ins=(x[:,None]**2+x**2)<9.95**2; T=[(Fa[n]+Va[n])[ins].max() for n in range(1,N)]; print('unreachable nodes inside the disc',[(int((ins&(Fa[n]<-1e8)).sum()),int((ins&(Va[n]<-1e8)).sum())) for n in range(1,N,20)]); print('tables %.0fs'%(time.time()-t0),'max of F+V over all states: per step max %.2f min %.2f ; value %.2f best %.2f'%(max(T),min(T),val/SC,BEST/SC))
def shift(f):      # s_n(h) of the best path at fixed price lam: s_n(h0)+A(h-h0)+B(h-h0)^2
    dh=float(sys.argv[5]) if len(sys.argv)>5 else 0.
    if dh<=0: return
    z,gc,ox,oy,oy1=model(N); hs=ca.SX.sym('h'); sub=lambda e:ca.substitute(e,z[-1],hs); G=ca.vertcat(sub(gc),sub(oy1)/1e3); S=ca.nlpsol('S','ipopt',{'x':z[:-1],'f':-(sub(ox)+lam*(sub(oy)-900))/1e6,'g':G,'p':hs},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.max_iter':3000,'ipopt.tol':1e-11,'ipopt.mu_init':1e-8,'ipopt.bound_push':1e-10,'ipopt.bound_frac':1e-10,'ipopt.bound_relax_factor':0,'ipopt.warm_start_init_point':'yes','ipopt.warm_start_bound_push':1e-10,'ipopt.warm_start_bound_frac':1e-10,'ipopt.warm_start_slack_bound_push':1e-10,'ipopt.warm_start_mult_bound_push':1e-10}); lb=np.r_[np.full(2*(N-1),-np.inf),np.zeros(N+1)]; ub=np.r_[np.full(2*(N-1),np.inf),np.full(N+1,1.4)]; R={}
    K=8; todo=[0.]+[dh*k/K for k in range(1,K+1)]+[-dh*k/K for k in range(1,K+1)]; last=None
    for d in todo:
        if d==0 or d==-dh/K: x0,lx,lg=(w,DU[0],DU[1]) if last is None else first
        else: x0,lx,lg=last
        r=S(x0=x0,lam_x0=lx,lam_g0=lg,p=h0+d,lbx=lb,ubx=ub,lbg=np.zeros(2*N+1),ubg=np.r_[np.zeros(2*N),np.inf]); q=np.array(r['x']).ravel(); vv=np.c_[q[:2*(N-1)].reshape(-1,2),q[2*(N-1)+1:2*(N-1)+N]]; last=(q,np.array(r['lam_x']).ravel(),np.array(r['lam_g']).ravel()); first=last if d==0 else first; R[d]=(np.array([2/(h0+d)*t[:2]+np.array(acc(*t)) for t in vv]),q); assert d or abs(-float(r['f'])*1e6-val)<1.,('continuation starts at another local solution',-float(r['f'])*1e6,val); print('price %.6f h %.4f value %.3f'%(lam,h0+d,-float(r['f'])*1e6),S.stats()['return_status'],'y_N %.3f'%float(ca.Function('y',[z],[oy])(np.r_[q,h0+d])))
    s0=R[0.][0]; A=np.zeros((N,4)); A[1:,:2]=(R[dh][0]-R[-dh][0])/2/dh; A[1:,2:]=(R[dh][0]+R[-dh][0]-2*s0)/2/dh**2; e=max(abs(s0+A[1:,:2]*d+A[1:,2:]*d*d-R[d][0]).max() for d in (dh/2,-dh/2)); print('shift: largest move %.5f, second order %.5f, error at half width %.2e, base against path %.2e'%(abs(A[:,:2]).max()*dh,abs(A[:,2:]).max()*dh*dh,e,abs(s0-s).max())); A.tofile(f)
with open(sys.argv[3],'wb') as f: np.array([N,m],np.int32).tofile(f); np.array([h0,lam,b,K,mu1,BEST/SC,val/SC,x[-1],0,0]).tofile(f); pth.tofile(f); Mq.tofile(f); Fa.tofile(f); Va.tofile(f); shift(f)
