"""ocfull.py rounds knots workers: optcdeg2 at full size. Speed tubes under the cutoff, every bound re-evaluated as a separable Lagrangian minimum (true v^2, valid for ANY multipliers)."""
import sys,numpy as np,time,warnings; warnings.filterwarnings('ignore'); from multiprocessing import Pool; import cvxpy as cp
N=50000; h=4e-4; a=8e-5; b=8e-6; UM=.2
def model():
    from show import read,readsol,solx,violation,objective
    P=read('optcdeg2')
    for i in range(N):
        J={j:float(c) for j,c in P.J[i].items() if c}; e=P.con[i]; vn=i+1 if i+1<N else 150000; un=100001+i if i+1<N else 150001
        assert J=={vn:1.0,N+i:b,un:-h},(i,J); assert P.cl[i]==P.cu[i]==0
        assert e[0]=='-' and e[2]==('v',i) and e[1][0]=='*' and float(e[1][1][1])==a and e[1][2][0]=='^' and e[1][2][1]==('v',i) and float(e[1][2][2][1])==2,(i,e)
        J={j:float(c) for j,c in P.J[N+i].items() if c}; assert J=={i:-h,N+i:-1.0,N+i+1:1.0} and P.cl[N+i]==P.cu[N+i]==0; q=P.con[N+i]; assert not q or (q[0]=='n' and float(q[1])==0)
        assert P.lb[un]==-UM and P.ub[un]==UM
        if i: assert P.lb[i]==-1
    assert P.lb[0]==P.ub[0]==0 and P.lb[N]==P.ub[N]==10 and P.lb[150000]==P.ub[150000]==0 and not any(P.g.values()); t=P.obj[1:]; assert len(t)==N+1 and sorted(z[2][1][1] for z in t)==list(range(N,2*N+1)) and all(float(z[1][1])==h/2 and float(z[2][2][1])==2 for z in t)
    x=min((np.array(solx(P,z)) for z in readsol('optcdeg2').values() if violation(P,solx(P,z))<1e-9),key=lambda z:objective(P,z)); assert P.n==150002; return objective(P,x),np.r_[x[:N],x[150000]],x[N:2*N+1],np.r_[x[100001:150000],x[150001]]
def qmin(q,l,L,U):   # min of q z^2+l z on [L,U], elementwise
    m=np.minimum(q*L*L+l*L,q*U*U+l*U); z=np.where(q>0,-l/np.where(q>0,2*q,1.),L); ok=(q>0)&(z>L)&(z<U); return np.where(ok,np.minimum(m,q*z*z+l*z),m)
def lag(th,lam,mu,sg,k,L,U,YL,YU,ub):   # lower bound of sg*v_k + th*(J-ub) (th=1,sg=0,ub=0: of J)
    lv=np.zeros(N+1); lv[:N]+=-h*lam-mu; lv[1:]+=mu; 
    if sg: lv[k]+=sg
    qv=np.r_[a*mu,0.]; ly=np.zeros(N+1); ly[:N]+=-lam+b*mu; ly[1:]+=lam; qy=np.full(N+1,th*h/2)
    p=np.concatenate([qmin(qv,lv,L,U),qmin(qy,ly,YL,YU),-UM*h*np.abs(mu)]); s=p.sum(); return s-th*ub-1e-12*np.abs(p).sum()-1e-9*max(1.,abs(th*ub))*0-1e-10
def solve(sg,k,L,U,YL,YU,ub):
    v=cp.Variable(N+1); y=cp.Variable(N+1); w=cp.Variable(N); u=cp.Variable(N); J=h/2*cp.sum_squares(y)
    e1=(y[1:]-y[:-1])/h-v[:-1]==0; e2=(v[1:]-v[:-1])/h+.2*w+.02*y[:-1]-u==0
    C=[e1,e2,v>=L,v<=U,u>=-UM,u<=UM,y[0]==10,w>=cp.square(v[:-1]),w<=cp.multiply((L+U)[:-1],v[:-1])-(L*U)[:-1]]
    if sg: cut=J<=ub; C.append(cut); p=cp.Problem(cp.Minimize(sg*v[k]),C)
    else: p=cp.Problem(cp.Minimize(J),C)
    try: p.solve(solver=cp.CLARABEL,max_threads=1)
    except Exception as e: return None
    if e1.dual_value is None: return None
    th=max(float(np.ravel(cut.dual_value)[0]),0.) if sg else 1.; l,m=e1.dual_value/h,e2.dual_value/h
    return max(lag(th,s*l,s*m,sg,k,L,U,YL,YU,ub if sg else 0.) for s in (1,-1)),p.value
def job(z): 
    k,sg,L,U,YL,YU,ub=z; return k,sg,solve(sg,k,L,U,YL,YU,ub)
def prop(L,U,YL,YU):  # exact one-step propagation, forward and backward, for every step
    E=1e-13
    for r in range(2):
        for i in range(N):
            YL[i+1]=max(YL[i+1],YL[i]+h*L[i]-E); YU[i+1]=min(YU[i+1],YU[i]+h*U[i]+E)   # v-a v^2 is increasing for v<6250
            L[i+1]=max(L[i+1],L[i]-a*L[i]**2-b*YU[i]-h*UM-E); U[i+1]=min(U[i+1],U[i]-a*U[i]**2-b*YL[i]+h*UM+E)
        for i in range(N-1,-1,-1):
            YL[i]=max(YL[i],YL[i+1]-h*U[i]-E); YU[i]=min(YU[i],YU[i+1]-h*L[i]+E); m2=max(L[i]**2,U[i]**2)
            L[i]=max(L[i],L[i+1]+b*YL[i]-h*UM-E); U[i]=min(U[i],U[i+1]+a*m2+b*YU[i]+h*UM+E)
    return L,U,YL,YU
if __name__=='__main__':
    RD,K,W=map(int,sys.argv[1:4]); t0=time.time(); ub,v0,y0,u0=model(); print('model matches, listed value %.9f'%ub,'%.0fs'%(time.time()-t0),flush=True); cut=ub*(1+1e-9)
    # start: v>=-1 -> y>=-10 -> v<=sqrt2 (a v^2 = .4h there) -> y<=10+20*sqrt2
    L=-np.ones(N+1); U=np.full(N+1,2**.5+1e-9); YL=np.full(N+1,-10-1e-9); YU=np.full(N+1,10+20*2**.5+1e-6); L[0]=U[0]=L[N]=U[N]=0.; YL[0]=YU[0]=10.; L,U,YL,YU=prop(L,U,YL,YU); P_=Pool(W); kn=np.linspace(0,N,K+2).astype(int)[1:-1]
    for r in range(RD+1):
        B=solve(0,0,L,U,YL,YU,0.); inside=bool(np.all(v0>=L-1e-9)&np.all(v0<=U+1e-9)&np.all(y0>=YL-1e-9)&np.all(y0<=YU+1e-9)); print('round',r,'CHECKED bound %.8f solver %.8f gap %.3e mean width %.4f listed inside tube %s %.0fs'%(B[0],B[1],(ub-B[0])/ub,np.mean(U-L),inside,time.time()-t0),flush=True); np.savez('runs/ocfull.npz',L=L,U=U,YL=YL,YU=YU)
        if (ub-B[0])/ub<5e-5 or r==RD: break
        bad=0
        for k,sg,z in P_.imap_unordered(job,[(int(k),sg,L,U,YL,YU,cut) for k in kn for sg in (1,-1)]):
            if z is None: bad+=1; continue
            if sg==1: L[k]=max(L[k],z[0])
            else: U[k]=min(U[k],-z[0])
        print('   failed solves',bad,flush=True); L,U,YL,YU=prop(L,U,YL,YU)
