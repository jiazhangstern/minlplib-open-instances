"""data of an spp instance for the bound: relaxation in path flows w(i,l,t), deliveries y(l,t), direct flows z; ranges for all totals under a cutoff"""
import sys,os,pickle,time; b=sys.argv[1]; CUT=float(sys.argv[2]); OUTF=sys.argv[3] if len(sys.argv)>3 else 'rng_%s.pkl'%b; sys.argv=['x',b]
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from gs import *; import highspy, scipy.sparse as sp
inf=1e30; a=G(b); N=a.N; nw=N.nw; A=N.A.tocsc()
def mk(A,c,u,ub,lo=None,eq=None):
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=A.shape[1]; lp.num_row_=A.shape[0]; lp.col_cost_=c; lp.col_lower_=np.zeros(A.shape[1]); lp.col_upper_=ub; lp.row_lower_=lo if lo is not None else np.full(A.shape[0],-inf); lp.row_upper_=u; lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; H.passModel(lp); return H
i=a.aq[N.qi,0]; l=a.aq[N.qi,1]; t=a.ay[N.yi,1]; D=a.D
ub=np.r_[np.minimum(np.minimum(D['su'][i],D['tu'][t]),D['pc'][l]),np.minimum(D['su'][a.az[:,0]],D['tu'][a.az[:,1]])]
H=mk(sp.vstack([A,sp.csc_matrix(N.c)]).tocsc(),N.c,np.r_[N.u,CUT],ub); H.run(); v0=H.getInfo().objective_function_value; x=np.array(H.getSolution().col_value); print('root',v0,'cutoff',CUT,'gap',CUT-v0)
n=nw+a.nz; bs=H.getBasis()
def rng(idx,co=None):
    idx=np.asarray(idx,np.int32); r=[]
    for s in (1.,-1.):
        c=np.zeros(n); c[idx]=s if co is None else s*np.asarray(co); H.changeColsCost(n,np.arange(n,dtype=np.int32),c); H.run(); r.append(s*H.getInfo().objective_function_value)
    return r[0],r[1]
t0=time.time(); SI=np.r_[i,a.az[:,0]]; TI=np.r_[t,a.az[:,1]]; LI=np.r_[l,np.full(a.nz,-1)]
RS=[rng(np.where(SI==k)[0]) for k in range(a.nS)]; RT=[rng(np.where(TI==k)[0]) for k in range(a.nT)]; RL=[rng(np.where(LI==k)[0]) for k in range(a.nL)]
print('source totals',[(k,round(r[0],1),round(r[1],1),D['su'][k]) for k,r in enumerate(RS)]); print('terminal totals',[(k,round(r[0],1),round(r[1],1),D['tu'][k]) for k,r in enumerate(RT)]); print('pool totals',[(k,round(r[0],1),round(r[1],1),D['pc'][k]) for k,r in enumerate(RL)]); print('%.1fs'%(time.time()-t0))
RY=[rng(np.where(np.r_[N.yi,np.full(a.nz,-1)]==k)[0]) for k in range(a.ny)]; RZ=[rng([nw+k]) for k in range(a.nz)]; RQ=[rng(np.where(np.r_[N.qi,np.full(a.nz,-1)]==k)[0]) for k in range(a.nq)]
print('y arcs that can be used',sum(r[1]>1e-6 for r in RY),'of',a.ny,'needed',sum(r[0]>1e-6 for r in RY)); print('direct',sum(r[1]>1e-6 for r in RZ),'of',a.nz,'needed',sum(r[0]>1e-6 for r in RZ)); print('source-pool arcs',sum(r[1]>1e-6 for r in RQ),'of',a.nq)
RW=np.zeros(nw); seen=np.zeros(nw)
H.changeColsCost(n,np.arange(n,dtype=np.int32),np.zeros(n))
for k in range(nw):          # largest value of a path; not needed once it was seen positive (then the plain limit is used)
    if seen[k]>1e-4: RW[k]=ub[k]; continue
    H.changeColCost(k,-1.); H.run(); xx=np.array(H.getSolution().col_value); seen=np.maximum(seen,xx[:nw]); RW[k]=xx[k] if xx[k]<=1e-4 else ub[k]; H.changeColCost(k,0.)
RW=list(RW); print('paths that can be used',sum(r>1e-6 for r in RW),'of',nw,'%.1fs'%(time.time()-t0))
pickle.dump(dict(cut=CUT,RS=RS,RT=RT,RL=RL,RY=RY,RZ=RZ,RQ=RQ,RW=RW),open((sys.argv[3] if len(sys.argv)>3 else 'rng_%s.pkl')%b if 0 else OUTF,'wb'))
