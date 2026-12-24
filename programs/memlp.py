"""value-function certificate for the 4-stage membrane cascade.  state (u=ln c, s=ln S); stage action (th=q/M0, ka=cp/c_out); D=1-th(1-ka); u'=u-ln D; s'=s+ln(1-th)-ln D.
g = pump + S[ L5 th ka/D + A th e^-u / T + B e^-u T' + CF e^-u dpi(ka e^u/D) ], J=131.8 T, T=min(ln(49ka/(1-ka)),Tcap)"""
import os; os.environ.setdefault('NUMBA_NUM_THREADS','4'); import numpy as np, math, sys, time, highspy; from numba import njit, prange; from memb import C, CONST, LOSS
AL=1.13572384718704e-8*7936.50793650794**.75/2.77777777777778e-7*6**.75; KA=C['KA']; CN=C['c51']/20; CV=6*C['c54']*C['e91']*C['e87']*C['K46']; CF=C['c54']*C['e91']*2.77777777777778e-5
L5=LOSS+C['c0']/100; AM=20*(CN+CV)/AL; BM=CF*AL/KA; TC=6*KA/AL; PUMP=C['c53']; BASE=CONST+C['c0']*1710.
U0,U1,S0_,S1=math.log(5),math.log(100),math.log(3300.),math.log(9000.)
@njit
def dpi(c): return 1e-5*(12.09*2499*c*c+3.66*49*c-8e-2*124999*c**3+2.592e-4*6249999*c**4)
@njit
def stage(u,s,th,ka):   # returns cost,u',s'
    D=1-th*(1-ka); T=min(math.log(49*ka/(1-ka)) if ka<1 else 99.,TC)
    if T<=0: return 1e18,0.,0.
    e=math.exp(-u); S=math.exp(s); a=AM*th; Ts=math.sqrt(a/BM); mod=a/T+BM*T if T<Ts else 2*math.sqrt(a*BM)
    return PUMP+S*(L5*th*ka/D+e*(mod+CF*dpi(ka/(e*D)))),u-math.log(D),s+math.log(1-th)-math.log(D)
@njit
def basis(u,s,du,ds,out):
    x=(2*u-U0-U1)/(U1-U0); y=(2*s-S0_-S1)/(S1-S0_); k=0
    a0,a1=1.,x
    for i in range(du+1):
        b0,b1=1.,y
        for j in range(ds+1): out[k]=a0*b0; k+=1; b0,b1=b1,2*y*b1-b0
        a0,a1=a1,2*x*a1-a0
@njit
def phi(c,u,s,du,ds):
    b=np.empty((du+1)*(ds+1)); basis(u,s,du,ds,b); r=0.
    for k in range(len(b)): r+=c[k]*b[k]
    return r
@njit(parallel=True)
def scan(kind,ci,co,beta,du,ds,X,out):   # slack of the inequality of each kind at sample points; kinds 0: first stage, 1: middle, 2: last (c_out=100, ka free)
    for i in prange(len(X)):
        u,s,th,ka=X[i]
        if kind==0: u,s=U0,S1
        if kind==2:      # th from c_out=100: D=e^u/100
            D=math.exp(u)/100; th=(1-D)/(1-ka) if ka<1 else 2.; X[i,2]=th
            if th>=1: out[i]=1e9; continue
        g,un,sn=stage(u,s,th,ka)
        if g>1e17 or un>U1+1e-9 or sn<S0_-1e-12: out[i]=1e9; continue
        out[i]=g+(phi(ci,u,s,du,ds) if kind else 0.)-(beta if kind==2 else phi(co,un,sn,du,ds))
def pts(n,rng,kind):
    X=np.empty((n,4)); X[:,0]=rng.uniform(U0,U1,n); X[:,1]=S1-(S1-S0_)*rng.random(n)**2; X[:,2]=rng.random(n)**rng.choice([.5,1,2],n); X[:,3]=.02+.98*rng.random(n)**rng.choice([1,2,4],n)
    for j,(l,h,p) in enumerate(((U0,U1,.12),(S0_,S1,.12),(1e-7,1-1e-6,.06),(.0202,1-1e-7,.06))):   # snap to the boundary often: polynomials misbehave at corners
        q=rng.random(n); X[q<p,j]=l; X[(q>=p)&(q<2*p),j]=h
        q=rng.random(n)<.1; w=(h-l)*.06*rng.random(q.sum()); X[q,j]=np.where(rng.random(q.sum())<.5,l+w,h-w)
    return X
CAP=116322.3
def solve(du,ds,rounds,TL,stages=4,seed=0,warm=None):
    rng=np.random.default_rng(seed); nb=(du+1)*(ds+1); nf=stages-1; nv=nf*nb+1; h=highspy.Highs(); h.setOptionValue('output_flag',False); inf=highspy.kHighsInf
    h.addVars(nv,np.full(nv,-1e6),np.full(nv,1e6)); h.changeObjectiveSense(highspy.ObjSense.kMaximize); h.changeColCost(nv-1,1.); h.changeColBounds(nv-1,-1e6,CAP-BASE); h.setOptionValue('solver','ipm'); h.setOptionValue('run_crossover','off'); h.setOptionValue('ipm_optimality_tolerance',1e-7); h.setOptionValue('threads',3); t0=time.time(); best=None; pool=[]
    def add(kind,f,X,marg):
        # f index: inequality number (0..stages-1)
        r=[];
        for u,s,th,ka in X:
            if f==0: u,s=U0,S1
            g,un,sn=stage(u,s,th,ka); idx=[];val=[]; b=np.empty(nb)
            if f>0: basis(u,s,du,ds,b); idx+=list(range((f-1)*nb,f*nb)); val+=list(b)
            if f<stages-1: basis(un,sn,du,ds,b); idx+=list(range(f*nb,(f+1)*nb)); val+=list(-b)
            else: idx.append(nv-1); val.append(-1.)
            h.addRow(marg-g,inf,len(idx),np.array(idx,np.int32),np.array(val))
    kinds=[0]+[1]*(stages-2)+[2]; marg=1.2 if stages==4 else 25.
    for f,k in enumerate(kinds):
        X=pts(6000,rng,k); o=np.empty(len(X)); z=np.zeros(nb); scan(k,z,z,0.,du,ds,X,o); X=X[o<1e8][:2500]; add(k,f,X,marg)
    for it in range(rounds):
        h.run(); x=np.array(h.getSolution().col_value); beta=x[-1]; cs=[x[i*nb:(i+1)*nb] for i in range(nf)]; w=0; tot=0; msg=[]
        wp=[]
        for f,k in enumerate(kinds):
            X=pts(400000,rng,k); o=np.empty(len(X)); ci=cs[f-1] if f else cs[0]; co=cs[f] if f<stages-1 else cs[0]; scan(k,ci,co,beta,du,ds,X,o); id=np.argsort(o)[:1500]; Y=X[id]; oy=o[id]; Y=np.vstack([Y,X[o<1e8][:1500]]); oy=np.r_[oy,o[o<1e8][:1500]]
            for _ in range(40):   # local random descent
                Z=Y+rng.normal(size=Y.shape)*np.array([.1,.05,.05,.03])*rng.choice([1,.3,.1,.03,.01],(len(Y),1)); Z[:,0]=np.clip(Z[:,0],U0,U1); Z[:,1]=np.clip(Z[:,1],S0_,S1); Z[:,2]=np.clip(Z[:,2],1e-9,1-1e-9); Z[:,3]=np.clip(Z[:,3],.0201,1-1e-9); oz=np.empty(len(Z)); scan(k,ci,co,beta,du,ds,Z,oz); q=oz<oy; Y[q]=Z[q]; oy[q]=oz[q]
            msg.append(oy.min()); wp.append(np.round(Y[oy.argmin()],4).tolist()); v=oy<marg*.5
            if v.any():
                Y=Y[v]; oy=oy[v]; id=np.argsort(oy); keep=[]
                for a in id:
                    if all(abs(Y[a]-Y[b]).max()>.02 for b in keep): keep.append(a)
                    if len(keep)>=250: break
                add(k,f,Y[keep],marg)
        val=BASE+beta+sum(min(m,0) for m in msg)
        if best is None or val>best[0]: best=(val,beta,[c.copy() for c in cs],du,ds)
        if it%5==0 or it==rounds-1: print(it,'LP bound %.4f'%(BASE+beta),'worst slacks',np.round(msg,3),'safe %.4f'%val,'%.0fs'%(time.time()-t0),'at',wp[int(np.argmin(msg))],'rows',h.getNumRow(),flush=True); np.savez('runs/memb_psi_tmp.npz',val=val,beta=beta,cs=np.array(cs),du=du,ds=ds)
        if min(msg)>(-.6 if stages==4 else -15) or time.time()-t0>TL: break
    print('best safe',best[0],'need',116318.03768055343); return best
if __name__=='__main__':
    # check of stage() against the exact stage model at the listed point
    from memb import stage as ex, X
    M0,c0,M,c=X[2],X[6],X[10],X[14]; th=1-M/M0; cp=(M0*c0-M*c)/(M0-M); r=stage(math.log(c0),math.log(M0*c0),th,cp/c); print('stage check',r[0]-C['c0']*(-(M*c-M0*c0)/100), 'exact',ex(M0,c0,M,c,85)['cost']-C['c0']*(M0-M),'state',math.exp(r[1]),c,math.exp(r[2]),M*c)
    du,ds,rn,TL=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); ns=int(sys.argv[5]) if len(sys.argv)>5 else 4; b=solve(du,ds,rn,TL,stages=ns); np.savez('runs/memb_psi%s.npz'%('' if ns==4 else ns),val=b[0],beta=b[1],cs=np.array(b[2]),du=du,ds=ds)
