"""slp3 search for any spp instance, thresholds relative to the objective.  gs.py INST SEED SECONDS   (shared best file INSTbest.npz with f,q; written atomically, a restart continues from it)
Loop: relax a few pools (their paths are free), linearise around the relaxed flows, trust-region sequential LP on the pool compositions, accept like annealing."""
from slp2 import *; from slp3 import get_s,put
class G(S2):
    def __init__(s_,b):
        super().__init__(b); a=s_; a.b=b; E=sp.csr_matrix
        a.Zs=sp.csc_matrix(np.vstack([a.Zc,np.zeros((a.nL,a.nz))])); a.bas=None
    def step(s_,q0,y0,D):
        a=s_; Qm=np.zeros((a.nS,a.nL)); Qm[a.I,a.Lq]=q0; mix=Qm[:,a.Ly]; Ym=np.zeros((a.nL,a.nT)); Ym[a.Ly,a.Jy]=y0; act=Ym.sum(1)[a.Lq]
        My=np.vstack([mix,a.Pm,a.Tm,(a.R@mix)*a.T_,np.zeros((a.nL,a.ny))]); Mq=np.vstack([a.srcM*act,np.zeros((a.nL+a.nT,a.nq)),a.R[:,a.I]*Ym[a.Lq][:,a.rt].T,a.sumq]); My[abs(My)<1e-11]=0; Mq[abs(Mq)<1e-11]=0; c=np.r_[a.ci[a.I]*act,a.ci@mix+a.rj[a.Jy],a.zc]
        M=sp.hstack([sp.csc_matrix(Mq),sp.csc_matrix(My),a.Zs]).tocsc(); n=M.shape[1]; z0=np.zeros(a.nL); H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=c; lp.col_lower_=np.r_[np.maximum(-q0,-D),np.zeros(a.ny+a.nz)]; lp.col_upper_=np.r_[np.minimum(1-q0,D),np.full(a.ny+a.nz,1e30)]; lp.row_lower_=np.r_[np.full(a.m,-1e30),z0]; lp.row_upper_=np.r_[a.rhs,z0]; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp)
        if a.bas is not None: H.setBasis(a.bas)
        H.setOptionValue('time_limit',60.); H.run(); a.nlp+=1
        if H.getModelStatus()!=highspy.HighsModelStatus.kOptimal: a.bas=None; a.lasty=y0; return q0,H.getInfo().objective_function_value
        a.bas=H.getBasis(); v=np.array(H.getSolution().col_value); q=np.maximum(q0+v[:a.nq],0); q/=np.bincount(a.Lq,q,a.nL)[a.Lq]; a.lasty=np.maximum(v[a.nq:a.nq+a.ny],0); return q,H.getInfo().objective_function_value
    def opt(s_,q,D=.1,it=40,give=None,tol=1e-6,early=8):      # give: stop when after `early` steps the value is still above give
        y,z,f=s_.stepY(q)
        for k in range(it):
            q1,pr=s_.step(q,y,D); y1,z1,f1=s_.stepY(q1); r=(f-f1)/max(f-pr,1e-12)
            if f-pr<tol*abs(f)*.01: break
            if f1<f-1e-9*abs(f): q,y,z,f=q1,y1,z1,f1; D=min(.5,D*2) if r>.6 else D if r>.25 else D/2
            else: D/=4
            if D<1e-6 or (give is not None and k>=early and f>give): break
        return f,q,y,z
    def full(s_,q,y,D,n1,give):
        best=None
        for k in range(n1):
            q,p,y1=s_.step2(q,y,D); y=.3*y+.7*y1; D*=.75; f=s_.stepY(q)[2]
            if best is None or f<best[0]: best=(f,q)
        if best[0]>give: return best
        r=s_.opt(best[1],D=max(D,.02),give=give); return r if r[0]<best[0] else best
if __name__=='__main__':
    b,seed,TL=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); p=S+b+'best.npz'; rng=np.random.default_rng(seed); a=G(b); t0=time.time(); c=get_s(p); r=a.opt(c[1]); best=cur=(r[0],r[1]); put(p,*best,seed); print('start %.4f after SLP %.4f'%(c[0],r[0]),'lps',a.nlp,'%.1fs'%(time.time()-t0),flush=True); k=last=0; sc=abs(best[0])*1e-4; T=[1.,3.,10.][seed%3]*sc
    while time.time()-t0<TL:
        k+=1; R=set(rng.choice(a.nL,min(a.nL,int(rng.choice([1,2,3,4,6],p=[.25,.3,.25,.12,.08]))),replace=False).tolist()); ns=float(rng.choice([1e-4,.01,.1])); q1,y1,v1=a.rel(cur[1],R,ns,rng); t1=time.time(); r=a.full(q1,y1,float(rng.choice([.05,.15,.4])),int(rng.choice([3,5,8])),cur[0]+60*sc); fl=''
        if r[0]<cur[0]-1e-6 or rng.random()<np.exp(-(r[0]-cur[0])/T):
            if abs(r[0]-cur[0])>.01*sc: last=k
            cur=(r[0],r[1])
        if r[0]<best[0]-1e-5: best=(r[0],r[1]); put(p,*best,seed); fl=' ***'
        if fl or k%20==0: print(k,sorted(R),'rel %.1f'%v1,'val %.3f'%r[0],'cur %.3f best %.4f'%(cur[0],best[0]),'%.1fs %.0f'%(time.time()-t1,time.time()-t0)+fl,flush=True)
        if k-last>25 or k%60==0: c=get_s(p); best=c if c[0]<best[0] else best; cur=best; last=k
    print('end best %.6f'%best[0],'trials',k)
