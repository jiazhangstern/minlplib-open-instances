"""trust-region sequential LP on v(q) = best value for fixed pool compositions q; starts from partial relaxations of the incumbent.  slp.py SEED SECONDS [startfile]"""
from relax import *
LB=-60696.361190443815
class SLP(Rel):
    def __init__(s_,b='b5'):
        super().__init__(b); a=s_; nR=len(a.rt); a.I,a.Lq,a.Ly,a.Jy=a.aq[:,0],a.aq[:,1],a.ay[:,0],a.ay[:,1]
        # fixed pattern pieces
        a.srcM=(np.arange(a.nS)[:,None]==a.I).astype(float); a.Tm=(np.arange(a.nT)[:,None]==a.Jy).astype(float); a.Pm=(np.arange(a.nL)[:,None]==a.Ly).astype(float); a.sumq=(np.arange(a.nL)[:,None]==a.Lq).astype(float); a.bas=None; a.nlp=0
    def step(s_,q0,y0,D):        # LP in (dq,y,z), returns new q and predicted value
        a=s_; Qm=np.zeros((a.nS,a.nL)); Qm[a.I,a.Lq]=q0; mix=Qm[:,a.Ly]; Ym=np.zeros((a.nL,a.nT)); Ym[a.Ly,a.Jy]=y0; Yl=Ym.sum(1); act=Yl[a.Lq]
        # rows: sources, pools, terminals, quality, sum dq=0
        My=np.vstack([mix,a.Pm,a.Tm,(a.R@mix)*a.T_,np.zeros((a.nL,a.ny))]); Mq=np.vstack([a.srcM*act,np.zeros((a.nL+a.nT,a.nq)),a.R[:,a.I]*Ym[a.Lq][:,a.rt].T,a.sumq]); Mz=np.vstack([a.Zc,np.zeros((a.nL,a.nz))])
        c=np.r_[a.ci[a.I]*act+0.,a.ci@mix+a.rj[a.Jy],a.zc]        # terminal revenue does not change with dq (sum dq=0)
        M=sp.csc_matrix(np.hstack([Mq,My,Mz])); n=M.shape[1]; lo=np.r_[np.maximum(-q0,-D),np.zeros(a.ny+a.nz)]; hi=np.r_[np.minimum(1-q0,D),np.full(a.ny+a.nz,1e30)]; z0=np.zeros(a.nL)
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=np.r_[np.full(a.m,-1e30),z0]; lp.row_upper_=np.r_[a.rhs,z0]; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp)
        if a.bas is not None: H.setBasis(a.bas)
        H.run(); a.bas=H.getBasis(); a.nlp+=1; x=np.array(H.getSolution().col_value); q=np.maximum(q0+x[:a.nq],0); q/=np.bincount(a.Lq,q,a.nL)[a.Lq]; return q,H.getInfo().objective_function_value
    def opt(s_,q,D=.1,it=60,cut=None,tol=1e-3,v=False):
        y,z,f=s_.stepY(q); bad=0
        for k in range(it):
            q1,pr=s_.step(q,y,D); y1,z1,f1=s_.stepY(q1); r=(f-f1)/max(f-pr,1e-12)
            if v: print('   ',k,'f %.4f pred %.4f new %.4f D %.2g'%(f-LB,pr-LB,f1-LB,D),flush=True)
            if f-pr<tol*.1: break
            if f1<f-1e-7:
                g=f-f1; q,y,z,f=q1,y1,z1,f1; D=min(.5,D*2) if r>.6 else D if r>.25 else D/2
                if cut and k>=8 and f-LB>cut: break
            else: D/=4
            if D<1e-6: break
        return f,q,y,z
    def paths(s_,q,R,noise,rng):       # solution with the pools R relaxed; returns the path flows
        N=s_.N; cols=[];cost=[];lab=[]
        for l in range(s_.nL):
            I=np.where(s_.pp==l)[0]
            if l in R: cols.append(s_.PM[l]); cost.append(N.c[I]+noise*rng.random(len(I))); lab.append(('w',l,I))
            else: Y=np.where(s_.Ly==l)[0]; B=sp.csc_matrix((q[N.qi[I]],(np.arange(len(I)),N.yi[I]-Y[0])),shape=(len(I),len(Y))); cols.append(s_.PM[l]@B); cost.append(B.T@N.c[I]); lab.append(('y',l,Y))
        cols.append(s_.ZM); cost.append(N.c[N.nw:]); M=sp.hstack(cols).tocsc(); M.eliminate_zeros(); n=M.shape[1]; H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=np.concatenate(cost); lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,1e30); lp.row_lower_=np.full(M.shape[0],-1e30); lp.row_upper_=N.u; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); H.run(); x=np.maximum(np.array(H.getSolution().col_value),0); q=q.copy(); o=0
        for t,l,I in lab:
            if t=='w':
                w=x[o:o+len(I)]; g=np.bincount(N.qi[I],w,s_.nq)
                if g.sum()>1e-6: J=s_.Lq==l; q[J]=g[J]/g.sum()
            o+=len(I)
        return q,H.getInfo().objective_function_value
if __name__=='__main__':
    seed,TL=int(sys.argv[1]),float(sys.argv[2]); rng=np.random.default_rng(seed); a=SLP(); fs=sys.argv[3] if len(sys.argv)>3 else None
    if fs: q=np.load(fs)
    else: f=np.load(R+'public/programs/runs/pbs_b5_5.npy'); q=a.norm(np.bincount(a.N.qi,f[:a.N.nw],a.nq),a.aq[:,1])
    t0=time.time(); r=a.opt(q,v=False); print('incumbent after SLP: loss %.4f'%(r[0]-LB),'%.1fs lps %d'%(time.time()-t0,a.nlp),flush=True); best=cur=(r[0],r[1]); k=0
    while time.time()-t0<TL:
        k+=1; R=set(rng.choice(a.nL,int(rng.integers(1,5)),replace=False).tolist()); q1,v1=a.paths(cur[1],R,float(rng.choice([1e-3,.02,.2])),rng); t1=time.time(); r=a.opt(q1,D=float(rng.choice([.03,.1,.3])),it=40,cut=60); g=r[0]-LB
        if r[0]<cur[0]-1e-6 or rng.random()<np.exp(-(r[0]-cur[0])/4): cur=(r[0],r[1])
        if r[0]<best[0]-1e-5: best=(r[0],r[1]); np.save(S+'slp_%d.npy'%seed,r[1])
        print(k,sorted(R),'relaxed %.2f'%(v1-LB),'SLP loss %.4f'%g,'cur %.3f best %.4f'%(cur[0]-LB,best[0]-LB),'%.1fs %.0f'%(time.time()-t1,time.time()-t0),flush=True)
        if k%15==0: cur=best
