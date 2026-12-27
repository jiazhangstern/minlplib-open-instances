"""Joint linear relaxation: flow model (rows of flow.py with mode binaries) + component rows (columns p, g).  Alternates with SCIP root cuts on the flow model.  joint.py ROUNDS SECONDS_SCIP"""
import sys,pickle,time,scipy.sparse as sp; sys.path[:0]=['../gab','work','.']; from benders import *; import pyscipopt as ps; from pyscipopt import quicksum
class Joint:
    def __init__(s,C,M):
        g,keep,ix,rows,lb,ub,c,it=M; s.M=M; s.C=C; s.n0=len(c); W=np.where(~C.isV)[0]; s.W=W; R=np.where(C.rW)[0]; s.R=R; A=C.A.tocsr()[R].tocoo(); mp=np.zeros(len(C.isV),int); mp[W]=s.n0+np.arange(len(W)); vi=np.where(C.isV)[0]; mp[vi]=[ix[int(j)] for j in C.vj[vi]]
        s.B=sp.csr_matrix((A.data,(A.row,mp[A.col])),shape=(len(R),s.n0+len(W))); s.lb=np.r_[lb,C.l[W]]; s.ub=np.r_[ub,C.u[W]]; s.c=np.r_[c,np.zeros(len(W))]; s.base=rows
    def lp(s,cuts,out=False):
        ix=s.M[2]; rr=s.base+cuts; I=[];J=[];D=[]
        for i,(_,r,_) in enumerate(rr):
            for j,v in r.items(): I.append(i); J.append(ix[j]); D.append(v)
        F=sp.csr_matrix((D,(I,J)),shape=(len(rr),len(s.c))); A=sp.vstack([s.B,F]).tocsr(); lo=np.r_[s.C.lo[s.R],[a for a,_,_ in rr]]; hi=np.r_[s.C.hi[s.R],[b for _,_,b in rr]]; lo=np.where(lo<-1e19,-np.inf,lo); hi=np.where(hi>1e19,np.inf,hi)
        h=highspy.Highs(); q=highspy.HighsLp(); q.num_col_=len(s.c); q.num_row_=len(lo); q.col_cost_=s.c; q.col_lower_=s.lb; q.col_upper_=s.ub; q.row_lower_=lo; q.row_upper_=hi; q.sense_=highspy.ObjSense.kMaximize; q.a_matrix_.format_=highspy.MatrixFormat.kRowwise; q.a_matrix_.start_=A.indptr; q.a_matrix_.index_=A.indices; q.a_matrix_.value_=A.data
        h.passModel(q); 
        for o,v in (('output_flag',out),('solver','ipm'),('run_crossover','off'),('threads',1)): h.setOptionValue(o,v)
        h.run(); S=h.getSolution(); x=np.array(S.col_value); y=np.array(S.row_dual); b,_=safe(A.tocsc(),s.c,0.,lo,hi,s.lb,s.ub,y); yc=np.zeros(len(s.C.lo)); yc[s.R]=y[:len(s.R)]; return b,x,s.C.cut(yc)
from dual import safe
def scipcuts(M,cuts,tl,seed=1):
    """root cuts of SCIP on the flow model; returned as (lo,row,hi) in original variables"""
    g,keep,ix,rows,lb,ub,c,it=M; m=ps.Model(); m.hideOutput(); key={i:j for j,i in ix.items()}; X=[m.addVar(lb=float(lb[i]),ub=float(ub[i]),vtype='B' if it[i] else 'C',name='x%d'%i) for i in range(len(c))]
    for a,r,b in rows+cuts:
        e=quicksum(v*X[ix[j]] for j,v in r.items()); 
        if a==b: m.addCons(e==a)
        elif a>-1e19 and b<1e19: m.addCons((e>=a)); m.addCons(e<=b)
        elif b<1e19: m.addCons(e<=b)
        else: m.addCons(e>=a)
    m.setObjective(quicksum(float(v)*X[i] for i,v in enumerate(c) if v),'maximize'); m.setPresolve(ps.SCIP_PARAMSETTING.OFF); m.setHeuristics(ps.SCIP_PARAMSETTING.OFF); m.setSeparating(ps.SCIP_PARAMSETTING.AGGRESSIVE)
    for q,v in (('limits/time',tl),('limits/nodes',1),('randomization/randomseedshift',seed),('separating/maxroundsroot',60),('separating/maxstallroundsroot',25),('presolving/maxrestarts',0),('propagating/maxroundsroot',0),('separating/gomory/freq',-1),('misc/usesymmetry',0),('branching/random/priority',1000000)): m.setParam(q,v)
    got=[]
    class E(ps.Eventhdlr):
        def eventinit(s): s.model.catchEvent(ps.SCIP_EVENTTYPE.NODEBRANCHED,s)
        def eventexit(s): s.model.dropEvent(ps.SCIP_EVENTTYPE.NODEBRANCHED,s)
        def eventexec(s,ev): pass
    class Br(ps.Branchrule):
        def branchexeclp(s,allow):
            if not got:
                for r in s.model.getLPRowsData():
                    if r.getOrigintype()==ps.SCIP_ROWORIGINTYPE.SEPA:
                        cc=r.getConstant(); d={key[int(q.getVar().name.replace('t_','')[1:])]:v for q,v in zip(r.getCols(),r.getVals())}; got.append((max(r.getLhs()-cc,-1e30) if r.getLhs()>-1e19 else -1e30,d,r.getRhs()-cc if r.getRhs()<1e19 else 1e30,abs(r.getDualsol()) if hasattr(r,'getDualsol') else 0.))
            return {'result':ps.SCIP_RESULT.DIDNOTRUN}
    m.includeBranchrule(Br(),'grab','',10000000,-1,1.); m.optimize(); return m.getDualbound(),[q[:3] for q in got]
if __name__=='__main__':
    C=Comp(); M=model('gabriel10'); J=Joint(C,M); x0=np.load('../gab/x10.npy'); ix=M[2]; xx=np.zeros(J.n0)
    for j in M[1]: xx[ix[j]]=x0[j]
    for z,L,c0,It,up,init,CC in M[0].nodes:
        inn=[f for f in L if L[f]<0 and f not in {r[3] for r in M[0].nodes}]; xx[ix['y',z]]=float(any(x0[f]>1e-7 for f in inn))
    test=lambda r:sum(v*xx[ix[j]] for j,v in r.items()); fn='../gab/state.pkl'; ben,fc=(pickle.load(open(fn,'rb')) if os.path.exists(fn) else ([],[])); t0=time.time(); best=1e9
    for k in range(int(sys.argv[1])):
        b,x,(a,r)=J.lp(fc); best=min(best,b); viol=test(a)-r; ben.append((-1e30,a,r)); print(k,'joint LP safe bound %.6f'%b,'fractional binaries',int(sum((x[:J.n0]>1e-5)&(x[:J.n0]<1-1e-5)&(M[7]==1))),'benders terms',len(a),'best point margin %.2e'%-viol,'%.0fs'%(time.time()-t0),flush=True); assert viol<1e-6
        d,new=scipcuts(M,fc+ben[-4:],float(sys.argv[2]),k); bad=[q for q in new if test(q[1])>q[2]+1e-6 or test(q[1])<q[0]-1e-6]; act=[]
        for q in fc:       # keep the flow cuts that are tight or nearly tight
            s=sum(v*x[ix[j]] for j,v in q[1].items()); 
            if min(q[2]-s,s-q[0])<1e-3: act.append(q)
        fc=act+[q for q in new if q not in bad]; print('   root of the flow model %.6f'%d,'cuts',len(new),'violated by the best point',len(bad),'kept',len(fc),'%.0fs'%(time.time()-t0),flush=True); pickle.dump((ben[-12:],fc),open(fn+'.t','wb')); os.replace(fn+'.t',fn)
