"""glider: optimise in the coarse-step regime.  python gl.py N seed secs [noise]"""
import sys,time,os; sys.path[:0]=['work','.']
from show import *; import numpy as np, casadi as ca
def idx(P,N):
    M=N+1; I=dict(x=0,vx=M,vy=2*M,cl=3*M); I['h']=next(j for j in range(4*M,P.n) if P.lb[j]==0 and P.ub[j]>1e300 and P.lb[j-1]<-1e300 and P.lb[j+1]<-1e300); I['y']=next(j for j in range(P.n) if P.lb[j]==1000); return I
def nlp(N,maxit=1500,cpu=100.):
    X=ca.SX.sym('x',N+1); Y=ca.SX.sym('y',N+1); U=ca.SX.sym('u',N+1); V=ca.SX.sym('v',N+1); C=ca.SX.sym('c',N+1); H=ca.SX.sym('h'); SX=1e4; SH=1e2     # x=SX*X etc
    q=(X*SX/100-2.5)**2; w=V-2.5*(1-q)*ca.exp(-q); v=ca.sqrt(U**2+w**2); L=7.91*v**2*C; D=(.26894+.55102642*C**2)*v**2; ax=-.01*(L*w/v+D*U/v); ay=.01*(L*U/v-D*w/v)-9.81; h=H*SH
    a,b=slice(0,N),slice(1,N+1); g=ca.vertcat(X[b]-X[a]-.5*h/SX*(U[a]+U[b]),Y[b]-Y[a]-.5*h/SX*(V[a]+V[b]),(U[b]-U[a])/h-.5*(ax[a]+ax[b]),(V[b]-V[a])/h-.5*(ay[a]+ay[b])); z=ca.vertcat(X,Y,U,V,C,H)
    S=ca.nlpsol('S','ipopt',{'x':z,'f':-X[N]/N,'g':g},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.max_iter':maxit,'ipopt.max_cpu_time':cpu,'ipopt.tol':1e-9,'ipopt.constr_viol_tol':1e-12,'ipopt.mu_strategy':'adaptive','ipopt.bound_relax_factor':0.})
    M=N+1; lb=np.r_[np.zeros(M),np.zeros(M),np.zeros(M),np.full(M,-np.inf),np.zeros(M),1e-3]; ub=np.r_[np.full(4*M,np.inf),np.full(M,1.4),np.inf]
    lb[0]=ub[0]=0; lb[M]=ub[M]=.1; lb[2*M-1]=ub[2*M-1]=.09
    for k in (2*M,3*M-1): lb[k]=ub[k]=13.23
    for k in (3*M,4*M-1): lb[k]=ub[k]=-1.288
    def run(z0): r=S(x0=np.clip(z0,lb,ub),lbx=lb,ubx=ub,lbg=0,ubg=0); z=np.array(r['x']).ravel(); return z,-float(r['f'])*N*SX,float(np.abs(np.array(r['g'])).max()),S.stats()['return_status']
    return run
def pack(P,N,x):
    I=idx(P,N); M=N+1; x=np.array(x); return np.r_[x[I['x']:I['x']+M]/1e4,x[I['y']:I['y']+M]/1e4,x[I['vx']:I['vx']+M],x[I['vy']:I['vy']+M],x[I['cl']:I['cl']+M],x[I['h']]/100]
def stretch(z,N,N2):
    M=N+1; B=[z[k*M:(k+1)*M] for k in range(5)]; o=[]
    for b in B:
        c=np.zeros(N2+1)
        for par in (0,1):
            k=np.arange(par,N+1,2); k2=np.arange(par,N2+1,2); c[k2]=np.interp(k2/N2,k/N,b[k])
        # keep both ends as they are
        c[:4]=b[:4]; c[-4:]=b[-4:]; o.append(c)
    o[0]=o[0]*N2/N if N2!=N else o[0]; return np.r_[np.concatenate(o),z[-1]]
if __name__=='__main__':
    N=int(sys.argv[1]); seed=int(sys.argv[2]); T=float(sys.argv[3]); rng=np.random.default_rng(seed); t0=time.time(); src=(100,200)[seed%2]; Q=read('glider%d'%src); d=max(readsol('glider%d'%src).values(),key=lambda d:solx(Q,d)[src]); z0=stretch(pack(Q,src,solx(Q,d)),src,N); run=nlp(N,cpu=T*.9); best=(-1,None); M=N+1
    fn='work/gl_%d_%d.npz'%(N,seed); noise=float(sys.argv[4]) if len(sys.argv)>4 else 0.
    if os.path.exists(fn): b=np.load(fn); best=(float(b['o']),b['z']); 
    k=0
    while time.time()-t0<T:
        z=(z0 if best[1] is None else best[1]).copy(); s=noise*(k>0 or seed>1); z[2*M:4*M]*=1+s*rng.normal(size=2*M); z[4*M:5*M]+=s*rng.normal(size=M)*.5; z[-1]*=np.exp(s*rng.normal())
        if len(sys.argv)>5:       # random starts: two alternating speeds, random step, y a hump
            h=np.exp(rng.uniform(np.log(5),np.log(900))); e=np.arange(M)%2; t=np.arange(M)/N; ph=rng.integers(0,2); br=rng.integers(2,N-2) if rng.random()<.5 else M; e=(e+ph+(np.arange(M)>br))%2
            u1,u2=rng.uniform(5,30,2); w1,w2=rng.uniform(0,10),-rng.uniform(0,10); c1,c2=rng.uniform(0,1.4,2); u=np.where(e,u1,u2); w=np.where(e,w1,w2); z=np.r_[np.r_[0,np.cumsum((u[1:]+u[:-1])/2)]*h/1e4,.1+rng.uniform(0,8)*4*t*(1-t),u,w,np.where(e,c1,c2),h/100]
        z,o,v,st=run(z); k+=1
        if v<1e-8 and o>best[0]+1e-3: best=(o,z); np.savez(fn,z=z,o=o)
        print(N,seed,k,'dist %.3f viol %.1e %s best %.3f h %.3f %.0fs'%(o,v,st,best[0],z[-1]*100,time.time()-t0),flush=True)
