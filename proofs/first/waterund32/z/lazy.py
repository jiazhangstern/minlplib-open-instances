"""row generation for the node LPs of wtbb.py: starts with the rows active in the parent, adds violated product rows; bound and infeasibility certificate recomputed over the rows used (valid for any subset of rows)"""
import wtbb,time; from wtbb import *
class Lazy(wtbb.Fast):
    TOL=1e-6; MAXR=40; OB=int(os.environ.get('OB','1')); GT=None; NS=int(os.environ.get('NS','2')); ST=0; LOG=None; RES=(); STL=[]; IT=(6000,1500); nob=nok=0
    def solve(s,lo,hi,basis=None,c=None,tl=120.):
        A,rl,ru,lo,hi=s.data(lo,hi); c=s.c if c is None else c; mt=A.shape[0]; S=s.S if hasattr(s,'S') else None
        if S is None: s.S=S={int(q):q for q in (highspy.HighsBasisStatus.kLower,highspy.HighsBasisStatus.kBasic,highspy.HighsBasisStatus.kUpper,highspy.HighsBasisStatus.kZero,highspy.HighsBasisStatus.kNonbasic)}
        kB=int(highspy.HighsBasisStatus.kBasic)
        if basis is None: act=np.arange(mt)
        else: act=np.r_[np.arange(s.nr),s.nr+np.nonzero(np.asarray(basis[1])[s.nr:]!=kB)[0]]
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',tl); B0=A[act]; lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=len(act); lp.col_cost_=c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=rl[act]; lp.row_upper_=ru[act]; lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=B0.indptr; lp.a_matrix_.index_=B0.indices; lp.a_matrix_.value_=B0.data; h.passModel(lp)
        if basis is not None: B=highspy.HighsBasis(); B.col_status=[S[int(q)] for q in basis[0]]; B.row_status=[S[int(q)] for q in np.asarray(basis[1])[act]]; B.valid=True; h.setBasis(B)
        inn=np.zeros(mt,bool); inn[act]=True; na=np.where(np.isfinite(np.where(rl<=-INF,-np.inf,rl)),1.,1.); s.rounds=0; s.its=0; last=None; zo=-INF; flat=0; s.stalled=False
        for rep in range(s.MAXR):
            if s.OB: h.setOptionValue('objective_bound',s.T+2e-3)
            h.setOptionValue('simplex_iteration_limit',s.IT[0] if last is None else s.IT[1])
            if s.ST: h.setOptionValue('simplex_strategy',s.ST if last is None else 1)
            h.run(); s.its+=max(0,h.getInfo().simplex_iteration_count); s.rounds+=1; st=h.modelStatusToString(h.getModelStatus())
            if s.LOG is not None: s.LOG.append((st[:7],h.getInfo().simplex_iteration_count,len(act),round(h.getInfo().objective_function_value,3)))
            if st=='Infeasible':
                try: q=h.getDualRay(); ya=np.array(q[-1] if isinstance(q,tuple) else q,float)
                except Exception: ya=np.zeros(0)
                if len(ya)==len(act) and np.abs(ya).max()>0:
                    ya=ya/np.abs(ya).max(); Ba=A[act]; hh=np.where(hi>=INF,2e7,hi); a_,b_=rl[act],ru[act]
                    for y_ in (ya,-ya):
                        z=np.where((y_>1e-12)&(a_<=-INF),0,y_); z=np.where((z<-1e-12)&(b_>=INF),0,z); z=np.where(abs(z)<1e-12,0,z); r=-(Ba.T@z); g=np.where(z>0,z*np.where(a_<=-INF,0,a_),z*np.where(b_>=INF,0,b_)).sum()+np.where(r>0,r*lo,r*hh).sum()
                        if g>1e-7: yf=np.zeros(mt); yf[act]=z; return 'Infeasible',INF,None,None,yf,None
                return super().solve(lo,hi,basis,c,min(tl,6.))                                          # certificate not good enough: full LP
            if s.OB and st!='Optimal' and 'ound' in st and st!='Unbounded':                       # stopped at the limit: accepted only if the recomputed bound confirms it
                so=h.getSolution(); ya=np.array(so.row_dual); s.nob+=1
                if len(ya)==len(act):
                    Ba=A[act]; a_,b_=rl[act],ru[act]; hh=np.where(hi>=INF,2e7,hi); z=np.where((ya>0)&(a_<=-INF),0,ya); z=np.where((z<0)&(b_>=INF),0,z); r=c-Ba.T@z; g=np.where(z>0,z*np.where(a_<=-INF,0,a_),z*np.where(b_>=INF,0,b_)).sum()+np.where(r>0,r*lo,r*hh).sum()
                    if g>=s.T: s.nok+=1; yf=np.zeros(mt); yf[act]=z; return 'cut off',g,None,None,yf,None
                h.setOptionValue('objective_bound',INF); h.run(); st=h.modelStatusToString(h.getModelStatus())
            if st not in ('Optimal','Infeasible') and last is not None and s.RES:                       # stalled: go on from the present basis with another pricing rule and without perturbation, then the primal method
                for k_ in s.RES:
                    if k_==1: h.setOptionValue('simplex_dual_edge_weight_strategy',0); h.setOptionValue('dual_simplex_cost_perturbation_multiplier',0.)
                    elif k_==2: h.setOptionValue('simplex_strategy',4)
                    elif k_==3: h.clearSolver(); h.setOptionValue('simplex_strategy',1); h.setOptionValue('simplex_dual_edge_weight_strategy',-1); h.setOptionValue('dual_simplex_cost_perturbation_multiplier',1.)
                    elif k_==4: h.clearSolver(); h.setOptionValue('solver','ipm'); h.setOptionValue('run_crossover','on')
                    h.setOptionValue('simplex_iteration_limit',s.IT[1]*3 if k_<4 else 2147483647); h.run(); st=h.modelStatusToString(h.getModelStatus()); h.setOptionValue('solver','choose'); s.STL.append((k_,st))
                    if s.LOG is not None: s.LOG.append(('R%d '%k_+st[:7],h.getInfo().simplex_iteration_count,len(act),round(h.getInfo().objective_function_value,3)))
                    if st in ('Optimal','Infeasible'): break
            if st not in ('Optimal','Infeasible'): s.stalled=True
            if st!='Optimal' and last is not None: st='Optimal'; break                            # stalled in a late round: the last solved round is used, its multipliers give a valid bound
            if st!='Optimal' and s.GT: return st,-INF,None,None,None,None
            if st!='Optimal': return super().solve(lo,hi,basis,c,min(tl,6.))
            so=h.getSolution(); x=np.array(so.col_value); v=np.maximum(np.where(rl<=-INF,-np.inf,rl)-A@x,A@x-np.where(ru>=INF,np.inf,ru)); sc=1+s.rs(A)*1.; v=v/sc; new=np.nonzero((v>s.TOL)&~inn)[0]
            if s.rounds>1 or True:
                z=h.getInfo().objective_function_value
                if z>=s.T+1e-3: b=h.getBasis(); last=(x,np.array(so.row_dual),act,np.array([int(q) for q in b.col_status],dtype=np.int8),np.array([int(q) for q in b.row_status],dtype=np.int8)); break
            b=h.getBasis(); last=(x,np.array(so.row_dual),act,np.array([int(q) for q in b.col_status],dtype=np.int8),np.array([int(q) for q in b.row_status],dtype=np.int8)); gain=z-zo; zo=z
            flat=flat+1 if s.rounds>1 and gain<(s.GT if s.GT else max(2e-4,.01*(s.T-z))) else 0
            if len(new)==0 or flat>=s.NS: break
            if len(new)>600: new=new[np.argsort(-v[new])[:600]]
            C=A[new]; h.addRows(len(new),np.where(rl[new]<=-INF,-INF,rl[new]),np.where(ru[new]>=INF,INF,ru[new]),C.nnz,C.indptr[:-1].astype(np.int32),C.indices.astype(np.int32),C.data); act=np.r_[act,new]; inn[new]=True
        x,yd,act,cs,rs_=last; y=np.zeros(mt); y[act]=yd; y=np.where((y>0)&(rl<=-INF),0,y); y=np.where((y<0)&(ru>=INF),0,y); r=c-A.T@y; hh=np.where(hi>=INF,2e7,hi); val=np.where(y>0,y*np.where(rl<=-INF,0,rl),y*np.where(ru>=INF,0,ru)).sum()+np.where(r>0,r*lo,r*hh).sum(); rs=np.full(mt,kB,dtype=np.int8); rs[act]=rs_
        return st,val,x,r,y,(cs,rs)
    def rs(s,A): return np.asarray(abs(A).max(1).todense()).ravel()
if __name__=='__main__':
    nm='waterund36'; bx=hull(nm,net(nm)); a,b=wtbb.Fast(nm,bx),Lazy(nm,bx); H,d,nd=pickle.load(open('runs/w2/wtbb_%s_a.pkl'%nm,'rb')); H.sort(key=lambda h:h[0]); r=np.random.default_rng(int(sys.argv[1])); P=[H[i] for i in r.choice(len(H),int(sys.argv[2]),replace=False)]; V=[]
    for q in (a,b):
        t=time.time(); V.append(np.array([q.solve(h[2],h[3],h[4])[1] for h in P])); print(type(q).__name__,'%.1fs'%(time.time()-t),flush=True)
    d=np.where(np.isinf(V[0])&np.isinf(V[1]),0,V[1]-V[0]); over=(V[0]>=a.T)==(V[1]>=a.T); print('bound difference min %.2e max %.2e'%(d[np.isfinite(d)].min(),d[np.isfinite(d)].max()),'same decision',int(over.sum()),'of',len(P),'stopped at the limit',b.nob,'confirmed',b.nok)
