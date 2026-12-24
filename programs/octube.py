"""octube.py N rounds knots workers: coarse copy (N steps, horizon 20) of optcdeg2; w=v^2 relaxed to [v^2, secant on tube]; tubes shrunk by bounding v at knots under the cutoff"""
import sys,numpy as np,time; from multiprocessing import Pool; import cvxpy as cp
N,RD,K,W=(list(map(int,sys.argv[1:5])) if len(sys.argv)>4 else [200,1,1,1]); T=20.; h=T/N
def build(L,U):
    v=cp.Variable(N+1); y=cp.Variable(N+1); w=cp.Variable(N); u=cp.Variable(N); J=h/2*cp.sum_squares(y)
    C=[v[0]==0,v[N]==0,y[0]==10,v>=L,v<=U,u>=-.2,u<=.2,y[1:]==y[:-1]+h*v[:-1],v[1:]==v[:-1]-.2*h*w-.02*h*y[:-1]+h*u,w>=cp.square(v[:-1]),w<=cp.multiply(L+U,v)[:-1]-(L*U)[:-1]]
    return v,y,w,u,J,C
def job(a):
    i,sg,L,U,ub=a; v,y,w,u,J,C=build(L,U); p=cp.Problem(cp.Minimize(sg*v[i]),C+[J<=ub])
    try: p.solve(solver=cp.CLARABEL)
    except Exception: return i,sg,None
    return i,sg,(sg*p.value if p.value is not None and p.status.startswith('optimal') else None)
def ub_(N):
    import casadi as ca
    v=ca.MX.sym('v',N+1); y=ca.MX.sym('y',N+1); u=ca.MX.sym('u',N); g=ca.vertcat(y[1:]-y[:-1]-h*v[:-1],v[1:]-v[:-1]+h*(.2*v[:-1]**2+.02*y[:-1]-u)); X=ca.vertcat(v,y,u); f=h/2*ca.sumsqr(y); lb=np.r_[-np.ones(N+1),-1e9*np.ones(N+1),-.2*np.ones(N)]; ubd=np.r_[1e9*np.ones(2*N+2),.2*np.ones(N)]; lb[0]=ubd[0]=0; lb[N]=ubd[N]=0; lb[N+1]=ubd[N+1]=10
    S=ca.nlpsol('s','ipopt',{'x':X,'f':f,'g':g},{'ipopt.print_level':0,'print_time':0}); r=S(x0=0,lbx=lb,ubx=ubd,lbg=0,ubg=0); return float(r['f']),np.array(r['x']).ravel()
if __name__=='__main__':
    t0=time.time(); ub,x=ub_(N); print('coarse optimum %.5f'%ub,'u switches',np.round(x[2*N+2::max(1,N//40)],3)); L=-np.ones(N+1); U=np.full(N+1,2.); R=.65
    kn=np.unique(np.linspace(0,N,K+1).astype(int)); P_=Pool(W)
    for r in range(RD):
        v,y,w,u,J,C=build(L,U); p=cp.Problem(cp.Minimize(J),C); p.solve(solver=cp.CLARABEL); print('round',r,'bound %.5f gap %.2e'%(p.value,(ub-p.value)/ub),'mean width %.4f'%np.mean(U-L),'%.0fs'%(time.time()-t0),flush=True)
        if (ub-p.value)/ub<5e-5: break
        for i,sg,b in P_.imap_unordered(job,[(int(i),sg,L,U,ub*(1+1e-7)) for i in kn for sg in(1,-1)]):
            if b is None: continue
            if sg==1: L[i]=max(L[i],b-1e-6)
            else: U[i]=min(U[i],b+1e-6)
        for i in range(1,N+1): L[i]=max(L[i],L[i-1]-R*h); U[i]=min(U[i],U[i-1]+R*h)
        for i in range(N-1,-1,-1): L[i]=max(L[i],L[i+1]-R*h); U[i]=min(U[i],U[i+1]+R*h)
