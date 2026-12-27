"""backward construction of storage functions for the glider model, step h fixed.  W_{N-1} = b psi - K psi^2 (psi=0 on the end curve), W_{n-1} = bicubic B-spline majorant of T W_n (NI x NI uniform cells on [-10,10]^2),
 (T W)(s') = max_c h(1,lam).v + W((4/h)v - s'),  bound = const + max_{c0,c1} [..]   bs.py N NI [OUT]"""
import sys,time,os,pickle; import numpy as np; from numba import njit,prange; from scipy.linalg import cholesky_banded,cho_solve_banded
from ip import acc,vel,s0c,g,CD0,CD2,CL,VF,W0
SC=1000.; RAD=9.9; SS=10.6; ENV=lambda k,d:float(os.environ.get(k,d))
FL=ENV('FL',1000.); rN=np.hypot(*VF); eD=VF/rN; eL=np.array([-VF[1],VF[0]])/rN
@njit(cache=True)
def pev(C,ni,x,y):      # x,y in [-1,1]; C flat (ni+3)^2, uniform cubic B-splines
    u=(x+1)*.5*ni; v=(y+1)*.5*ni; i=min(ni-1,max(0,int(u))); j=min(ni-1,max(0,int(v))); u-=i; v-=j; m=ni+3
    a0=(1-u)**3/6; a1=(3*u**3-6*u*u+4)/6; a3=u**3/6; a2=1-a0-a1-a3; b0=(1-v)**3/6; b1=(3*v**3-6*v*v+4)/6; b3=v**3/6; b2=1-b0-b1-b3; k=i*m+j; o=0.
    for a in (a0,a1,a2,a3): o+=a*(b0*C[k]+b1*C[k+1]+b2*C[k+2]+b3*C[k+3]); k+=m
    return o
def mono(ni,x,y):
    x=np.atleast_1d(x); y=np.atleast_1d(y); m=ni+3
    def B(x): u=(x+1)*.5*ni; i=np.clip(u.astype(int),0,ni-1); u=u-i; return i,np.stack([(1-u)**3/6,(3*u**3-6*u*u+4)/6,(-3*u**3+3*u*u+3*u+1)/6,u**3/6],1)
    i,a=B(x); j,b=B(y); M=np.zeros((len(x),m*m)); r=np.arange(len(x))
    for p in range(4):
        for q in range(4): M[r,(i+p)*m+j+q]=a[:,p]*b[:,q]
    return M
@njit(cache=True)
def wend(sx,sy,h,b,K):      # psi: drag component minus its value on the curve; s'_N=(2/h)v_N-A(v_N,c)
    r=np.sqrt(13.23**2+1.288**2); ax=2/h*13.23-sx; ay=-2/h*1.288-sy+g; dx,dy=13.23/r,-1.288/r; lx,ly=1.288/r,13.23/r; D=-(ax*dx+ay*dy)/(r*r); c=(ax*lx+ay*ly)/(r*r*CL); q=(D-CD0-CD2*c*c)*r*r; return b*q-K*q*q,c,q
@njit(cache=True)
def nxt(C,deg,last,h,lam,b,K,px,py,c,vm,RD,EC):
    u,e=vel(px,py,c,h); sx,sy=4/h*u-px,4/h*e-py
    if e<vm or sx*sx+sy*sy>RD*RD: return -1e9
    w=wend(sx,sy,h,b,K)[0] if last else pev(C,deg,sx/SS,sy/SS); return h*(u+lam*e)/SC+min(w,EC+.125*h*h*lam/g/SC*(sx*sx+sy*sy))      # capped by the energy bound
@njit(cache=True)
def T1(C,deg,last,h,lam,b,K,px,py,vm,RD,nc,EC):
    best=-1e9; bc=0.; F=np.empty(nc)
    for d in range(nc): F[d]=nxt(C,deg,last,h,lam,b,K,px,py,1.4*(d/(nc-1))**1.7,vm,RD,EC)
    for d in range(nc):
        f=F[d]
        if f<-1e8: continue
        lo=1.4*(max(d-1,0)/(nc-1))**1.7; hi=1.4*(min(d+1,nc-1)/(nc-1))**1.7; c0=1.4*(d/(nc-1))**1.7
        if f>best: best=f; bc=c0
        for sd in (0,1):      # next to an infeasible grid point: go to the edge of the feasible set
            dd=d-1 if sd==0 else d+1
            if dd<0 or dd>=nc or F[dd]>-1e8: continue
            x=c0; y=lo if sd==0 else hi
            for _ in range(45):
                m=.5*(x+y)
                if nxt(C,deg,last,h,lam,b,K,px,py,m,vm,RD,EC)>-1e8: x=m
                else: y=m
            f1=nxt(C,deg,last,h,lam,b,K,px,py,x,vm,RD,EC)
            if f1>best: best=f1; bc=x
            if sd==0: lo=x
            else: hi=x
        if (d>0 and F[d-1]>f) or (d<nc-1 and F[d+1]>f): continue
        gr=.6180339887498949; x1=hi-gr*(hi-lo); x2=lo+gr*(hi-lo); f1=nxt(C,deg,last,h,lam,b,K,px,py,x1,vm,RD,EC); f2=nxt(C,deg,last,h,lam,b,K,px,py,x2,vm,RD,EC)
        for _ in range(36):
            if f1>f2: hi=x2; x2=x1; f2=f1; x1=hi-gr*(hi-lo); f1=nxt(C,deg,last,h,lam,b,K,px,py,x1,vm,RD,EC)
            else: lo=x1; x1=x2; f1=f2; x2=lo+gr*(hi-lo); f2=nxt(C,deg,last,h,lam,b,K,px,py,x2,vm,RD,EC)
        if f1>best: best=f1; bc=x1
    return best,bc
@njit(parallel=True,cache=True)
def TT(C,deg,last,h,lam,b,K,S,RD,nc,EC):
    o=np.empty(len(S)); c=np.empty(len(S))
    for i in prange(len(S)): o[i],c[i]=T1(C,deg,last,h,lam,b,K,S[i,0],S[i,1],-1e9,RD,nc,EC)
    return o,c
@njit(cache=True)
def basis(S,ni):      # first index and the 16 weights of every row
    m=ni+3; k=len(S); J=np.empty(k,np.int64); B=np.empty((k,16))
    for r in range(k):
        u=(S[r,0]/SS+1)*.5*ni; v=(S[r,1]/SS+1)*.5*ni; i=min(ni-1,max(0,int(u))); j=min(ni-1,max(0,int(v))); u-=i; v-=j; J[r]=i*m+j
        a=((1-u)**3/6,(3*u**3-6*u*u+4)/6,(-3*u**3+3*u*u+3*u+1)/6,u**3/6); b=((1-v)**3/6,(3*v**3-6*v*v+4)/6,(-3*v**3+3*v*v+3*v+1)/6,v**3/6)
        for p in range(4):
            for q in range(4): B[r,4*p+q]=a[p]*b[q]
    return J,B
@njit(cache=True)
def Ax(J,B,m,x):
    o=np.empty(len(J))
    for r in range(len(J)):
        t=0.
        for p in range(4):
            k=J[r]+p*m
            for q in range(4): t+=B[r,4*p+q]*x[k+q]
        o[r]=t
    return o
@njit(cache=True)
def Aty(J,B,m,y):
    o=np.zeros(m*m)
    for r in range(len(J)):
        for p in range(4):
            k=J[r]+p*m
            for q in range(4): o[k+q]+=B[r,4*p+q]*y[r]
    return o
@njit(cache=True)
def gram(J,B,m,w):    # lower banded storage ab[d,j]=H[j+d,j]
    ab=np.zeros((3*m+4,m*m)); off=np.array([p*m+q for p in range(4) for q in range(4)])
    for r in range(len(J)):
        for a in range(16):
            t=w[r]*B[r,a]; ja=J[r]+off[a]
            for b in range(a,16): ab[off[b]-off[a],ja]+=t*B[r,b]
    return ab
def lp(JB,m,b,w,x0,z0,its=80):      # min w'x, Ax>=b with the sparse rows JB, primal-dual; x0 strictly feasible
    J,B=JB; k=len(b); x=x0.copy(); s=Ax(J,B,m,x)-b; z=z0.copy()
    for it in range(its):
        rp=s-(Ax(J,B,m,x)-b); rd=w-Aty(J,B,m,z); mu=z@s/k; ob=max(1,abs(w@x)); er=np.abs(rd).max()/np.abs(w).max()
        if mu*k<1e-8*ob and er<1e-7 or mu*k<1e-12*ob: break
        ab=gram(J,B,m,z/s); ab[0]+=1e-13*ab[0].max()+1e-13*ab[0]; L=cholesky_banded(ab,lower=True,check_finite=False,overwrite_ab=True); sol=lambda r:cho_solve_banded((L,True),r,check_finite=False)
        def di(rc):
            dx=sol(Aty(J,B,m,rc/s+z/s*rp)-rd); ds=Ax(J,B,m,dx)-rp; return dx,ds,(rc-z*ds)/s
        mx=lambda v,q:min(1.,float((-v[q<0]/q[q<0]).min())) if (q<0).any() else 1.
        dx,ds,dz=di(-s*z); ap,ad=mx(s,ds),mx(z,dz); sg=min(1,max(1e-4,(((z+ad*dz)@(s+ap*ds))/k/mu)**3)); dx,ds,dz=di(sg*mu-s*z-ds*dz); ap,ad=.995*mx(s,ds),.995*mx(z,dz); x=x+ap*dx; s=s+ap*ds; z=z+ad*dz
    return x,s,z,it
@njit(cache=True)
def ipv(W,S0,S):
    m=W.shape[0]; dl=2*S0/(m-1); o=np.empty(len(S))
    for r in range(len(S)):
        u=(S[r,0]+S0)/dl; v=(S[r,1]+S0)/dl; i=min(m-2,max(0,int(u))); j=min(m-2,max(0,int(v))); u-=i; v-=j; o[r]=(1-u)*((1-v)*W[i,j]+v*W[i,j+1])+u*((1-v)*W[i+1,j]+v*W[i+1,j+1])
    return o
class BW:
    def __init__(s,N,h,lam,deg,V,b,K):      # V: reference path (v_n,c_n), n=1..N-1
        s.N,s.h,s.lam,s.deg,s.b,s.K=N,h,lam,deg,b,K; s.nm=(deg+3)**2; s.V=V; a=np.array([acc(*v) for v in V]); s.sp=2/h*V[:,:2]-a; s.s=2/h*V[:,:2]+a; s.C=np.zeros((N,s.nm)); s.loss=np.zeros(N); s.wl=ENV('WL',1e-2); s.wg=ENV('WG',1e-4); s.pw=ENV('PW',2.); s.rng=np.random.default_rng(int(ENV('SEED',0))); cc=np.linspace(0,1.4,2001); SN=np.array([2/h*VF-np.array(acc(*VF,c)) for c in cc]); EX=.125*h*h*lam/g/SC; kap=h*2/3*np.sqrt(g/(3*lam*CD0))/SC; s.EC=-EX*((SN**2).sum(1).min()-1e-3)+kap*(N-1-np.arange(N)); s.paths=[(1.,s.sp.copy())]; s.M=ENV('M',300.); s.g0=ENV('G0',1.); s.fb=None
    def setfb(s,fn,pv):      # numeric forward program: U_n(s) = best value - constant - F_n(s), used only to aim the fit
        D=np.load(fn); s.fx=D['x']; s.F=D['F'].astype(float); s.opt=pv/SC-(s.h*VF[0]+s.lam*(s.h*VF[1]+100.))/SC
    def U(s,n,S): return s.opt-ipv(s.F[n],s.fx[-1],S)
    def pts(s,ng): x=SS*np.linspace(-1,1,ng); return np.array([(a,b) for a in x for b in x])
    def run(s,ng=33,nl=160,log=False):
        N,h,deg=s.N,s.h,s.deg; G=s.pts(ng); G2=s.pts(2*ng+1); JG,BG=basis(G2,deg); t0=time.time()
        for n in range(N-1,1,-1):      # W_{n-1} from W_n
            last=n==N-1; EX=.5*h*h*s.lam/(4*g)/SC; f=lambda S:TT(s.C[n],deg,last,h,s.lam,s.b,s.K,S*np.minimum(1,RAD/np.maximum(1e-9,np.hypot(S[:,0],S[:,1])))[:,None],SS,33,s.EC[n])[0]+EX*np.maximum(0,(S**2).sum(1)-RAD**2); cap=lambda S:s.EC[n-1]+EX*(S**2).sum(1); o=s.sp[n-1]; LS=[];LW=[]
            for wp,pp in s.paths:
                q=pp[n-1]
                if not np.isfinite(q[0]): continue
                r=10**s.rng.uniform(-2,.4,nl); th=s.rng.uniform(0,2*np.pi,nl); Lp=q+np.c_[r*np.cos(th),r*np.sin(th)]; r=np.r_[0.,r]; Lp=np.r_[[q],Lp]; k=(Lp**2).sum(1)<RAD**2; LS.append(Lp[k]); LW.append(wp*np.where(r==0,1.,s.wl/(r+.02)**s.pw/nl)[k])
            S=np.r_[np.concatenate(LS),G]; k1=len(S)-len(G); cp=cap(S); U=s.U(n-1,S); tw=np.minimum(f(S),cp); fe=tw[0]+EX*((S**2).sum(1)-o@o)-s.M; b=np.minimum(cp,np.maximum(tw,np.minimum(U-s.M/3,fe))); gp=np.maximum(U-b,0); w=1/(np.minimum(gp,1e6)+s.g0); w[U>cp+s.M]=ENV('WU',1e-3)/s.M; w[:k1]*=s.wl*len(G)/max(1,k1); w[k1:]*=s.wg; w[0]+=w.sum()*.02; w/=w.sum()
            m=deg+3; J,B=basis(S,deg); wt=Aty(J,B,m,w); cp2=cap(G2); fg=np.minimum(cp2,np.maximum(np.minimum(f(G2),cp2),np.minimum(s.U(n-1,G2)-s.M/3,tw[0]+EX*((G2**2).sum(1)-o@o)-s.M))); og=np.ones(len(G2),bool)
            for rd in range(8):
                x0=np.full(s.nm,b.max()+100.); x,_,_,it=lp((J,B),m,b,wt,x0,np.r_[w,np.full(len(b)-len(w),1e-6*w.sum()/len(b))]); v=fg-Ax(JG,BG,m,x); v[~og]=-1e9; q=np.argsort(-v)[:200]; q=q[v[q]>1e-3]
                if not len(q): break
                J=np.r_[J,JG[q]]; B=np.r_[B,BG[q]]; b=np.r_[b,fg[q]]
            # local ascent of the violation from the worst points
            x=x+max(0.,v.max()); s.C[n-1]=x; base=h*(s.V[n-1,0]+s.lam*s.V[n-1,1])/SC+(0. if last else pev(s.C[n],deg,*(s.s[n-1]/SS))); s.loss[n-1]=pev(x,deg,*(o/SS))-base
            if log and (n%5==0 or n>N-4): print('n',n-1,'loss %.3f'%(SC*s.loss[n-1]),'TW-path %.3f'%(SC*(tw[0]-base)),'rounds',rd,'viol %.4f'%(SC*max(0,v.max())),'coef %.0f'%np.abs(x[1:]).max(),'%.0fs'%(time.time()-t0),flush=True)
        return s.start()
    def roll(s,c0,c1):      # greedy path of the certificate from the start (c0,c1); returns s'_n, losses
        N,h=s.N,s.h; P=np.full((N,2),np.nan); q=np.array(s0c(c0,h)); L=np.zeros(N); X=0.; Y=h*VF[1]+1000.; c=c1; pr=[]
        for n in range(1,N):
            P[n-1]=q
            if n>1:
                v,c=T1(s.C[n],s.deg,n==N-1,h,s.lam,s.b,s.K,*q,-1e9,SS,101,s.EC[n])
                if v<-1e8: L[n]=np.inf; break
                L[n]=min(pev(s.C[n-1],s.deg,*(q/SS)),s.EC[n-1]+.125*h*h*s.lam/g/SC*(q@q))-v
            u,e=vel(*q,c,h); X+=h*u; Y+=h*e; pr.append((u,e,c)); q=np.array([4/h*u,4/h*e])-q
        return P,L*SC,X+h*VF[0],Y,np.array(pr),wend(*q,h,s.b,s.K)
    def start(s,k=57):
        h=s.h; vm=1.288-2000/h; best=(-1e9,); s.all=[]
        for c0 in 1.4*np.linspace(0,1,k)**2:
            v,c=T1(s.C[1],s.deg,False,h,s.lam,s.b,s.K,*s0c(c0,h),vm,SS,101,s.EC[1]); best=max(best,(v,c0,c)); s.all.append((v,c0,c))
        s.top=best; return SC*best[0]+h*VF[0]+s.lam*(h*VF[1]+100.)
if __name__=='__main__':
    N,deg=int(sys.argv[1]),int(sys.argv[2]); p=np.load('pt_%d.npz'%N); z,mu,h=p['z'],p['mu'],float(p['h']); lam=float(p['lam']); V=np.c_[z[:2*(N-1)].reshape(-1,2),z[2*(N-1)+1:2*(N-1)+N]]; m=mu[:2*N].reshape(N,2); pv=h*(VF[0]+V[:,0].sum()); a=acc(*V[-1]); se=2/h*V[-1,:2]+np.array(a); pe=h/2*m[-1]/SC
    e=1e-5; gr=np.array([wend(se[0]+e,se[1],h,1.,0.)[0]-wend(se[0]-e,se[1],h,1.,0.)[0],wend(se[0],se[1]+e,h,1.,0.)[0]-wend(se[0],se[1]-e,h,1.,0.)[0]])/2/e; b=pe@gr/(gr@gr); print('N',N,'h',h,'lam',lam,'end price',pe,'b',b,'mismatch',pe-b*gr,'psi at end',wend(*se,h,1.,0.))
    t0=time.time(); B=BW(N,h,lam,deg,V,b,ENV('K',1000.)); B.setfb(os.environ['FB'],pv); best=1e18; cst=h*VF[0]+lam*(h*VF[1]+100.)
    for it in range(int(ENV('ITS',6))):
        v=B.run(ng=int(ENV("NG",33)),log=bool(ENV("LOG",0)))
        if v<best and len(sys.argv)>3: pickle.dump(dict(N=N,h=h,lam=lam,deg=deg,C=B.C,b=b,K=B.K,V=V,bound=v),open(sys.argv[3],'wb'))
        best=min(best,v); A=np.array(B.all); loc=[i for i in range(len(A)) if (i==0 or A[i,0]>=A[i-1,0]) and (i==len(A)-1 or A[i,0]>A[i+1,0])]; print('it',it,'bound %.1f'%v,'excess %.1f'%(v-pv),'path losses %.1f'%(SC*B.loss.sum()),'%.0fs'%(time.time()-t0))
        for i in sorted(loc,key=lambda i:-A[i,0])[:3]:
            P,L,X,Y,pr,en=B.roll(A[i,1],A[i,2]); print('    start c0 %.3f c1 %.3f value %.1f'%(A[i,1],A[i,2],SC*A[i,0]+cst),'greedy path x %.0f y %.0f x+lam(y-900) %.0f'%(X,Y,X+lam*(Y-900)),'losses %.0f'%L.sum(),'end psi %.4f c_N %.3f'%(en[2],en[1]),'largest loss at',int(np.argmax(L)),'%.0f'%L.max(),flush=True)
            if SC*A[i,0]+cst>pv+20: B.paths.append((ENV('WP',.3),P))
        if v<pv+ENV('TOL',50.): break
