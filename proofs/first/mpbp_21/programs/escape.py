"""lean model with an escape: one more binary e; e = 1 allows the empty plan and has the value CUT, e = 0 is the model itself (every row that the empty plan breaks gets the term rhs*e).
HiGHS receives the empty plan as known solution, so it prunes and fixes by the value CUT.  Optimal with value CUT = nothing above CUT (+ gap).
python work/escape.py NN SECONDS SEED V cut=CUT BOX... [mc] [v]      status Cutoff = nothing above CUT, Optimal = a relaxed plan above CUT was found (saved in runs/imp_NN_TAG_*.npz).  Restarts of the tree search are off unless 'restart' is given (they threw away the tree and cost up to a factor 3)"""
import sys; sys.path[:0]=['work','.']
from lean import *
def escape(m,cut):
    """adds e to the collector m (rows are stored in m.st/ix/v); returns the index of e and the known solution"""
    fixed=[j for j in range(len(m.c)) if m.l[j]==m.u[j]!=0]; assert len(fixed)==1 and m.l[fixed[0]]==1; e=m.var(0,1,cut-m.const,1); st=[0];ix=[];v=[]; n=0
    for r in range(len(m.rl)):
        a,b=m.st[r],m.st[r+1]; ix+=m.ix[a:b]; v+=m.v[a:b]; lo,hi=m.rl[r],m.ru[r]; assert fixed[0] not in m.ix[a:b]; q=lo if lo>0 else hi if hi<0 else 0      # the empty plan has activity 0
        if q: assert lo<=q<=hi; ix.append(e); v.append(q); n+=1; assert lo<=q
        st.append(len(ix))
    m.st,m.ix,m.v=st,ix,v; x=np.zeros(len(m.c)); x[fixed[0]]=1; x[e]=1; return e,x,n
def solve(cm,V,cut,extra,mc,tl,seed,verbose=False,cb=None,opts=()):
    m=build(cm,V,mc,extra=extra); e,x,n=escape(m,cut); h=m.model()
    for k,v in (('output_flag',verbose),('time_limit',tl),('random_seed',seed),('threads',1),('mip_rel_gap',0.),('mip_abs_gap',.01))+tuple(opts): h.setOptionValue(k,v)
    s=highspy.HighsSolution(); s.col_value=list(x); h.setSolution(s)
    if cb: h.setCallback(lambda k,ms,out,i,u:cb(m,e,out),None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.run(); q=h.getInfo(); return h.modelStatusToString(h.getModelStatus()),q.objective_function_value,q.mip_dual_bound,q.mip_node_count,m,e,np.array(h.getSolution().col_value)
if __name__=='__main__':
    n,tl,seed,V,cut=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),[float(v) for v in sys.argv[4].split(',')],None; o=sys.argv[5:]; cut=float([q[4:] for q in o if q[:4]=='cut='][0]); cm=CM('mpbp_'+n); t0=time.time(); tag=os.environ.get('TAG',str(os.getpid())); k_=[0]
    def cb(m,e,out):
        x=np.array(out.mip_solution)
        if len(x)==len(m.c) and x[e]<.5: f,z=plan(cm,m,x); k_[0]+=1; np.savez('runs/imp_%s_%s_%03d.npz'%(n,tag,k_[0]),f=f,z=z,v=float(np.dot(np.array(m.c),x)))
    st,ob,bd,nd,m,e,x=solve(cm,V,cut,[q for q in o if q.count(':')==2],'mc' in o,tl,seed,'v' in o,cb,[] if 'restart' in o else [('mip_allow_restart',False)])
    if st=='Optimal' and x[e]>.5: assert abs(ob-cut)<1e-6 and bd<=cut+.02,(ob,bd); st='Cutoff'      # nothing above the target
    print('RESULT','mpbp_'+n,sys.argv[4],o,'seed',seed,'cols',len(m.c),'rows',len(m.rl),st,'obj %.4f'%ob,'bound %.4f'%bd,'nodes',nd,'%.0fs'%(time.time()-t0),flush=True)
