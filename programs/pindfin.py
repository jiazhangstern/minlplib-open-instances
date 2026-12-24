"""concavity of the profit on the proven ranges (states clipped to their proven ranges), then the bound"""
import pind,pickle; from pind import *
def model2(bd):
    lo,hi=bd['p']; td=IV(TD0,TD0); s=IV(S0,S0); cs=IV(CS0,CS0); r=IV(R0,R0); J=IV(0.,0.)
    def cl(x,k,t): x.l=max(x.l,bd[k][0][t]); x.h=min(x.h,bd[k][1][t]); assert x.l<=x.h; return x
    for t in range(T):
        e=np.eye(T)[t]; p=IV(lo[t],hi[t],e,e.copy()); td=cl(add((.87,td),(-.13,p),float(dem[t])),'td',t); A=add((1.,cs),(.75,s)); B=add((.1,p),1.1)
        def fx(a,b):
            y=a+b
            for _ in range(60): y=y-(y-a-b*np.exp(-LN*y))/(1+b*LN*np.exp(-LN*y))
            return y
        c0,c1=max(fx(A.l,B.l),bd['cs'][0][t]),min(fx(A.h,B.h),bd['cs'][1][t]); ph=(np.exp(-LN*c1),np.exp(-LN*c0)); den=(1+B.l*LN*ph[0],1+B.h*LN*ph[1]); il,ih=1/den[1],1/den[0]
        a,b=im(B.gl,B.gh,*ph); gl,gh=im(A.gl+a,A.gh+b,il,ih); u,v=out(B.gl,B.gh,gl,gh); u,v=im(u,v,-LN*ph[1],-LN*ph[0]); w,z=out(gl,gh,gl,gh); np.fill_diagonal(w,np.where((gl<=0)&(gh>=0),0,np.minimum(gl**2,gh**2))); w,z=im(w,z,B.l*LN*LN*ph[0],B.h*LN*LN*ph[1]); Hl,Hh=im(A.Hl+u+u.T+w,A.Hh+v+v.T+z,il,ih)
        cs=IV(c0,c1,gl,gh,Hl,Hh); phi=comp(cs,ph[0],ph[1],-LN*ph[1],-LN*ph[0],LN*LN*ph[0],LN*LN*ph[1]); s=cl(add((.75,s),(1.,mul(B,phi))),'s',t); d=cl(add((1.,td),(-1.,s)),'d',t); r=cl(add((1.,r),(-1.,d)),'r',t); ir=comp(r,1/r.h,1/r.l,-1/r.l**2,-1/r.h**2,2/r.h**3,2/r.l**3); J=add((1.,J),(float(beta[t]),mul(d,add((1.,p),(-250.,ir)))))
    return J
if __name__=='__main__':
    bd=pickle.load(open('runs/pind_bd.pkl','rb')); lo,hi=bd['p']; print('p ranges',np.round(lo,1),np.round(hi,1),'listed inside',bool(((p0>lo)&(p0<hi)).all())); print('cs end',bd['cs'][0][-1],bd['cs'][1][-1])
    J=model2(bd); M=.5*(J.Hl+J.Hh); M=.5*(M+M.T); Rd=.5*(J.Hh-J.Hl); best=9
    # best diagonal D with D-Rd psd (then |z|'Rd|z| <= z'Dz) and M+D as negative as possible: small SDP
    import cvxopt; from cvxopt import matrix,solvers; solvers.options['show_progress']=False
    c=matrix([0.]*T+[1.]); G1=np.zeros((T*T,T+1)); G2=np.zeros((T*T,T+1))
    for i in range(T): G1[i*T+i,i]=-1; G2[i*T+i,i]=1; G2[i*T+i,T]=-1
    so=solvers.sdp(c,Gs=[matrix(G1),matrix(G2)],hs=[matrix(-Rd),matrix(-M)]); D=np.array(so['x']).ravel()[:T]; D+=max(0,-np.linalg.eigvalsh(np.diag(D)-Rd)[0])+1e-9; assert np.linalg.eigvalsh(np.diag(D)-Rd)[0]>=0
    print('contributions to the radius by price',np.round(D,3))
    U=M+np.diag(D); e=np.linalg.eigvalsh(U)[-1]; print('largest eigenvalue of the upper Hessian over the whole range %.5f'%e)
    if e<0:
        J0,_=model(p0,p0); g=.5*(J0.gl+J0.gh); print('CONCAVE: any feasible path beats the listed one by at most %.3e'%(.5*g@np.linalg.solve(-U,g)))
