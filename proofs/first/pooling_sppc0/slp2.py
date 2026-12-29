"""as slp.py, but phase 1 linearises around the flows of the relaxed solution (not re-optimised), so moved pools keep a gradient.  slp2.py SEED SECONDS [start.npy]"""
from slp import *
class S2(SLP):
    def rel(s_,q,R,noise,rng):      # relaxed solution: q and y (aggregated) for all pools
        N=s_.N; cols=[];cost=[];lab=[]
        for l in range(s_.nL):
            I=np.where(s_.pp==l)[0]
            if l in R: cols.append(s_.PM[l]); cost.append(N.c[I]+noise*rng.random(len(I))); lab.append(('w',l,I))
            else: Y=np.where(s_.Ly==l)[0]; B=sp.csc_matrix((q[N.qi[I]],(np.arange(len(I)),N.yi[I]-Y[0])),shape=(len(I),len(Y))); cols.append(s_.PM[l]@B); cost.append(B.T@N.c[I]); lab.append(('y',l,Y))
        cols.append(s_.ZM); cost.append(N.c[N.nw:]); M=sp.hstack(cols).tocsc(); M.eliminate_zeros(); n=M.shape[1]; H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=np.concatenate(cost); lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,1e30); lp.row_lower_=np.full(M.shape[0],-1e30); lp.row_upper_=N.u; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); H.run(); x=np.maximum(np.array(H.getSolution().col_value),0); q=q.copy(); y=np.zeros(s_.ny); o=0
        for t,l,I in lab:
            if t=='w':
                w=x[o:o+len(I)]; g=np.bincount(N.qi[I],w,s_.nq); y+=np.bincount(N.yi[I],w,s_.ny)
                if g.sum()>1e-6: J=s_.Lq==l; q[J]=g[J]/g.sum()
            else: y[I]=x[o:o+len(I)]
            o+=len(I)
        return q,y,H.getInfo().objective_function_value
    def step2(s_,q0,y0,D):       # like step, returns the y of the LP too
        q,p=s_.step(q0,y0,D); return q,p,s_.lasty
    def step(s_,q0,y0,D):
        a=s_; Qm=np.zeros((a.nS,a.nL)); Qm[a.I,a.Lq]=q0; mix=Qm[:,a.Ly]; Ym=np.zeros((a.nL,a.nT)); Ym[a.Ly,a.Jy]=y0; act=Ym.sum(1)[a.Lq]
        My=np.vstack([mix,a.Pm,a.Tm,(a.R@mix)*a.T_,np.zeros((a.nL,a.ny))]); Mq=np.vstack([a.srcM*act,np.zeros((a.nL+a.nT,a.nq)),a.R[:,a.I]*Ym[a.Lq][:,a.rt].T,a.sumq]); Mz=np.vstack([a.Zc,np.zeros((a.nL,a.nz))]); c=np.r_[a.ci[a.I]*act,a.ci@mix+a.rj[a.Jy],a.zc]
        M=sp.csc_matrix(np.hstack([Mq,My,Mz])); n=M.shape[1]; z0=np.zeros(a.nL); H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=c; lp.col_lower_=np.r_[np.maximum(-q0,-D),np.zeros(a.ny+a.nz)]; lp.col_upper_=np.r_[np.minimum(1-q0,D),np.full(a.ny+a.nz,1e30)]; lp.row_lower_=np.r_[np.full(a.m,-1e30),z0]; lp.row_upper_=np.r_[a.rhs,z0]; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp)
        if a.bas is not None: H.setBasis(a.bas)
        H.run(); a.bas=H.getBasis(); a.nlp+=1; v=np.array(H.getSolution().col_value); q=np.maximum(q0+v[:a.nq],0); q/=np.bincount(a.Lq,q,a.nL)[a.Lq]; a.lasty=np.maximum(v[a.nq:a.nq+a.ny],0); return q,H.getInfo().objective_function_value
    def full(s_,q,y,D,n1,cut):
        best=None
        for k in range(n1):
            q,p,y1=s_.step2(q,y,D); y=.3*y+.7*y1; D*=.75
            f=s_.stepY(q)[2]
            if best is None or f<best[0]: best=(f,q)
        if best[0]-LB>cut: return best
        r=s_.opt(best[1],D=max(D,.02),it=40,cut=cut/2); return r if r[0]<best[0] else best
if __name__=='__main__':
    seed,TL=int(sys.argv[1]),float(sys.argv[2]); rng=np.random.default_rng(seed); a=S2(); q=np.load(sys.argv[3]); t0=time.time(); r=a.opt(q); best=cur=(r[0],r[1]); print('start loss %.4f'%(best[0]-LB),flush=True); k=0; out=S+'s2_%d.npy'%seed; last=0
    while time.time()-t0<TL:
        k+=1; R=set(rng.choice(a.nL,int(rng.choice([1,2,2,3,3,4,6])),replace=False).tolist()); ns=float(rng.choice([1e-4,.01,.1])); q1,y1,v1=a.rel(cur[1],R,ns,rng); t1=time.time(); D=float(rng.choice([.05,.15,.4])); r=a.full(q1,y1,D,int(rng.choice([3,5,8])),80)
        if r[0]<cur[0]-1e-6 or rng.random()<np.exp(-(r[0]-cur[0])/1.5): cur=(r[0],r[1]); last=k
        flag=''
        if r[0]<best[0]-1e-5: best=(r[0],r[1]); np.save(out,r[1]); flag=' ***'
        print(k,sorted(R),'rel %.2f'%(v1-LB),'loss %.3f'%(r[0]-LB),'cur %.3f best %.4f'%(cur[0]-LB,best[0]-LB),'%.1fs %.0f'%(time.time()-t1,time.time()-t0)+flag,flush=True)
        if k-last>25: cur=best; last=k
