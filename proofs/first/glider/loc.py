"""local check: multipliers at the stored point and sign of the reduced Hessian of the Lagrangian when only y_N (price lam) is relaxed; unknowns (v_k,c_k), h fixed or free"""
import sys,os; import numpy as np, casadi as ca; HERE=os.path.dirname(os.path.abspath(__file__))
from scipy.linalg import null_space
def pt(N):
    global read,readsol,solx
    sys.path[:0]=[HERE,HERE+'/../..']; from gl import read,readsol,solx,pack
    P=read('glider%d'%N); d={}
    if N==400:
        for l in open(HERE+'/../../results/sol/glider400.sol'):
            q=l.split()
            try: d[q[0]]=float(q[1])
            except: pass
        x=solx(P,d)
    else: d=max(readsol('glider%d'%N).values(),key=lambda d:solx(P,d)[N]); x=solx(P,d)
    return P,x,pack(P,N,x)
def model(N):
    # variables: v_1..v_{N-1} (2), c_0..c_N, h ; s eliminated. equality: (2/h)(v_{k+1}-v_k)-a_k-a_{k+1}=0
    V=ca.SX.sym('V',2,N-1); C=ca.SX.sym('C',N+1); h=ca.SX.sym('h'); vf=ca.DM([13.23,-1.288]); vs=[vf]+[V[:,k] for k in range(N-1)]+[vf]; q=6.25; w0=2.5*(1-q)*np.exp(-q)
    def acc(v,c,w=0.):
        u,e=v[0],v[1]-w; r=ca.sqrt(u*u+e*e); D=.0026894+.0055102642*c*c; return ca.vertcat(-.0791*c*r*e-D*r*u,.0791*c*r*u-D*r*e-9.81)
    a=[acc(vs[k],C[k],w0 if k==0 else 0.) for k in range(N+1)]; g=ca.horzcat(*[(vs[k+1]-vs[k])-h/2*(a[k]+a[k+1]) for k in range(N)]); S=vf
    for k in range(N-1): S=S+vs[k+1]
    x=h*S[0]; y=1000+h*S[1]; y1=1000+h/2*(vf[1]+vs[1][1]); z=ca.vertcat(ca.vec(V),C,h); return z,ca.vec(g),x,y,y1
if __name__=='__main__':
    from gl import *
    for N in [int(v) for v in sys.argv[1:]]:
        P,x,Z=pt(N); M=N+1; X,Y,Ux,Vy,C=[Z[k*M:(k+1)*M] for k in range(5)]; hh=Z[-1]*100; z,g,ox,oy,oy1=model(N); G=ca.vertcat(g,oy-900,oy1); f=ca.Function('f',[z],[ox,G,ca.jacobian(ox,z),ca.jacobian(G,z)]); z0=np.r_[np.c_[Ux[1:-1],Vy[1:-1]].ravel(),C,hh]; ub=np.r_[np.full(2*(N-1),1e9),np.full(N+1,1.4),1e9]; lb=np.r_[np.full(2*(N-1),-1e9),np.zeros(N+1),0]
        nz=len(z0); act=[(j,1) for j in range(nz) if z0[j]>ub[j]-1e-6]+[(j,-1) for j in range(nz) if z0[j]<lb[j]+1e-6]; fr=[j for j in range(nz) if j not in {a for a,_ in act}]
        for it in range(4):   # Newton on constraints
            o,Gv,go,J=[np.array(v) for v in f(z0)]; z0[fr]-=np.linalg.lstsq(J[:,fr],Gv.ravel(),rcond=None)[0]
        o,Gv,go,J=[np.array(v) for v in f(z0)]; mu=np.linalg.lstsq(J[:,fr].T,go.ravel()[fr],rcond=None)[0]; r=go.ravel()-J.T@mu; print('N',N,'x_N %.4f'%o[0,0],'constraint',abs(Gv).max(),'dual residual',abs(r[fr]).max(),'lam (price of y_N) %.6f'%-mu[-2],'price y1 %.4f'%-mu[-1],'active c',[(j-2*(N-1),s,round(r[j],3)) for j,s in act][:60],'h %.5f'%z0[-1])
        m=ca.SX.sym('m',G.shape[0]); Hf=ca.Function('H',[z,m],[ca.hessian(ox-ca.dot(m,G),z)[0]]); H=np.array(Hf(z0,mu))
        for tag,rows,vv in (('all constraints, h free',slice(None),fr),('y_N relaxed, y1 kept, h fixed',[i for i in range(len(mu)) if i!=len(mu)-2],fr[:-1])):
            Q=null_space(J[rows][:,vv]); e=np.linalg.eigvalsh(Q.T@H[np.ix_(vv,vv)]@Q); print('  ',tag,'dim',Q.shape[1],'largest eigenvalues',e[-4:],'smallest',e[0])
        np.savez(HERE+'/pt_%d.npz'%N,z=z0,mu=mu,lam=-mu[-2],N=N,h=z0[-1])
