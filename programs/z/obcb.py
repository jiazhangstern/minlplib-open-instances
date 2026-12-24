"""python z/obc.py name passes workers [tag] : certified range tightening from the limits in the model file only. Env FAC: cost limit = listed value*(1+FAC), default -1e-4.
Every accepted step is logged with the ranges it used and its row multipliers (runs/w2/cert_<name><tag>.pkl); z/chk.py replays the log in exact arithmetic."""
import signal; from lazy import *
FAC=float(os.environ.get('FAC','-1e-4')); B_=1
class Oc(Lazy):
    def __init__(s,nm,box):
        super().__init__(nm,box); s.lim=s.N.UB*(1+FAC); s.T=INF; s.GT=2e-3; s.OB=0; s.IT=(int(os.environ.get('IT1','12000')),2500); s.ST=4; s.A=sp.vstack([s.A,sp.csr_matrix(s.c.reshape(1,-1))],format='csr'); s.rl=np.r_[s.rl,-INF]; s.ru=np.r_[s.ru,s.lim]; s.nr+=1
    TR=0.; DROP=os.environ.get('DROP',''); TOL=float(os.environ.get('TOL','0'))
    def drop(s,q): load=q[0] in 'wW' and q[1]>=s.N.no; return (load and 'l' in s.DROP) or (q[0] in 'wW' and not load and 'o' in s.DROP)
    def ipm(s,l,u,c,tl=90.):
        """interior point without crossover; only the multipliers are used, the bound is recomputed from them"""
        A,rl,ru,lo,hi=s.data(l,u); full=A.shape[0]; keep=None
        if s.DROP:                                                               # leave out product rows (any subset of rows gives a valid bound); their multipliers are zero
            if not hasattr(s,'kp'): s.kp=np.r_[np.arange(s.nr),s.nr+np.nonzero(np.repeat([not s.drop(s.names[int(q)]) for q in s.z],4))[0]]
            keep=s.kp; A=A[keep]; rl=rl[keep]; ru=ru[keep]
        sc=1/np.maximum(np.sqrt(np.asarray(abs(A).max(1).todense()).ravel()),1e-3); As=sp.csr_matrix(sp.diags(sc)@A); h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('solver','ipm'); h.setOptionValue('run_crossover','off'); s.TOL and [h.setOptionValue(o_,s.TOL) for o_ in ('ipm_optimality_tolerance','primal_feasibility_tolerance','dual_feasibility_tolerance')]; h.setOptionValue('time_limit',tl); lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=A.shape[0]; lp.col_cost_=c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=np.where(rl<=-INF,-INF,rl*sc); lp.row_upper_=np.where(ru>=INF,INF,ru*sc); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=As.indptr; lp.a_matrix_.index_=As.indices; lp.a_matrix_.value_=As.data; h.passModel(lp); h.run(); y=np.array(h.getSolution().row_dual); s.its=0; s.obj=h.getInfo().objective_function_value; s.st=h.modelStatusToString(h.getModelStatus())
        if len(y)!=A.shape[0]: return s.st,-INF,None,None,None,None
        y=np.where(abs(y)<s.TR*max(abs(y).max(),1e-300),0,y)*sc; y=np.where((y>0)&(rl<=-INF),0,y); y=np.where((y<0)&(ru>=INF),0,y); r=c-A.T@y; v=np.where(y>0,y*np.where(rl<=-INF,0,rl),y*np.where(ru>=INF,0,ru)).sum()+np.where(r>0,r*lo,r*np.where(hi>=INF,2e7,hi)).sum(); 
        if keep is not None: y_=np.zeros(full); y_[keep]=y; y=y_
        return s.st,v,None,None,y,None
    def ipmcost(s,l,u,tl=None):
        """lowest cost on a box by interior point, without the cost row; if the recomputed bound exceeds the limit: multipliers of a contradiction with the cost row"""
        k=s.nr-1; keep=s.ru[k]; s.ru[k]=INF
        try: o=s.ipm(l,u,s.c,tl=tl or float(os.environ.get('TLI','6')))
        finally: s.ru[k]=keep
        if o[4] is None or not o[1]>s.lim*(1+1e-9): return o[1],None
        y=o[4]; y[k]=-1.; return o[1],y
    def rng(s,j,lo,hi,basis):
        w=max(hi[j]-lo[j],1e-9); rec=[]
        for sg in (1,-1):
            c=np.zeros(s.n); c[j]=sg/w; o=s.ipm(lo,hi,c) if os.environ.get('MODE')=='ipm' else s.solve(lo,hi,basis,c=c,tl=float(os.environ.get('TLR','12')))
            if o[0]=='Infeasible' and o[4] is not None: i=np.nonzero(o[4])[0]; return [('inf',j,sg,0.,i,o[4][i])]
            if o[4] is None or not np.isfinite(o[1]): continue
            v=o[1]*w; v=sg*(v-1e-7*(1+abs(v)))                                   # new end of the range, moved outward
            if (sg>0 and v>lo[j]+1e-3*w) or (sg<0 and v<hi[j]-1e-3*w): i=np.nonzero(o[4])[0]; rec.append(('rng',j,sg,v,i,o[4][i]))
        return rec
def ini(nm,box,basis): global Q; signal.signal(signal.SIGINT,signal.SIG_IGN); Q=Oc(nm,box); Q.bs=basis
def task(a): j,l,u=a; s=Q; lo,hi=s.lo.copy(),s.hi.copy(); lo[s.bv]=l; hi[s.bv]=u; t=time.time(); return j,l,u,s.rng(j,lo,hi,s.bs),time.time()-t
if __name__=='__main__':
    nm,NP,NW=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); tag=sys.argv[4] if len(sys.argv)>4 else ''; t0=time.time(); OUT='runs/w2/cert_%s%s.pkl'%(nm,tag); assert tag or 'SRC' not in os.environ; F=Oc(nm,{}); F.ST=0; F.NS=5; F.GT=1e-5; F.IT=(20000,6000); bv=F.bv; lo,hi=F.lo.copy(),F.hi.copy(); log=[]; bas=None; prev=None; ZB='runs/w2/zboot_%s.pkl'%nm
    if os.path.exists(ZB): q=pickle.load(open(ZB,'rb'))[1]; k=F.nr-1; bas=(q[0],np.r_[q[1][:k],np.int8(1),q[1][k:]])            # start basis from the interior point run; the cost row is basic
    done=False; w00=hi-lo; inside=lambda: bool((F.x0>=lo-1e-6*(1+abs(F.x0))).all() and (F.x0<=hi+1e-6*(1+abs(F.x0))).all())
    if 'SRC' in os.environ:
        C0=pickle.load(open('runs/w2/cert_%s%s.pkl'%(nm,os.environ['SRC'].replace('-','')),'rb')); assert C0['lim']==F.lim and not C0['closed']; log=list(C0['log'])
        for c_ in filter(None,os.environ.get('CUTS','').split(';')): *k_,sg_,v_=c_.split(','); log.append((None,None,('cut',F.m.n[(k_[0],*map(int,k_[1:]))],1 if sg_=='>' else -1,float(v_),np.zeros(0,np.int64),np.zeros(0))))
        for _,_,e in log: j=e[1]; (lo.__setitem__(j,max(lo[j],e[3])) if e[2]>0 else hi.__setitem__(j,min(hi[j],e[3])))
        from ipmf import ipmroot; o=ipmroot(F,lo,hi); bas=o[5]; print('piece',os.environ.get('CUTS',''),'start root %.4f %s'%(o[1],o[0]),'%.0fs'%(time.time()-t0),flush=True)
    def save(): pickle.dump(dict(name=nm,fac=FAC,lim=F.lim,lo0=F.lo[bv],hi0=F.hi[bv],bv=bv,log=log,closed=done),open(OUT,'wb'))
    last=[-1e30]
    def root():
        global bas
        from ipmf import ipmroot
        o=ipmroot(F,lo,hi) if bas is None else F.solve(lo,hi,bas,tl=5.)
        if bas is not None and o[0]!='Infeasible' and (o[5] is None or o[0]!='Optimal' or o[1]<last[0]-1e-3): o=ipmroot(F,lo,hi)              # warm start failed or lost ground: interior point root
        last[0]=max(last[0],o[1]) if np.isfinite(o[1]) else last[0]
        if o[5] is not None: bas=o[5]
        return o
    print(nm,'limit %.6f'%F.lim,'listed %.6f'%F.N.UB,'vars',F.n,'products',F.p,'unbounded variables',int((F.data(lo,hi)[4]>=INF).sum()),flush=True)
    for ps in range(NP):
        w1=(hi-lo).copy()
        for g in ('TC','F','y'):
            t=time.time(); o=root(); print('pass',ps,g,'root %.4f %s'%(o[1],o[0]),'listed point inside',inside(),'root LP %.0fs total %.0fs'%(time.time()-t,time.time()-t0),flush=True)
            if o[0]=='Infeasible' and o[4] is not None: i=np.nonzero(o[4])[0]; log.append((lo[bv].copy(),hi[bv].copy(),('inf',-1,0,0.,i,o[4][i]))); done=True; break
            js=[int(j) for j in bv if F.names[j][0] in g and hi[j]-lo[j]>1e-6*(1+abs(hi[j]))]; js.sort(key=lambda j:-(hi[j]-lo[j])/max(w00[j],1e-12)); n=0; slow=0.; tp=time.time(); w0=(hi-lo).copy()
            with mp.get_context('spawn').Pool(NW,ini,(nm,{},bas)) as pool:
                it=iter(js); run=[]; more=True
                while (more or run) and not done:
                    while more and len(run)<NW+2:
                        j=next(it,None)
                        if j is None: more=False; break
                        run.append(pool.apply_async(task,((j,lo[bv],hi[bv]),)))
                    for q in [q for q in run if q.ready()]:
                        run.remove(q); j,l,u,rec,dt=q.get(); n+=1; slow=max(slow,dt)
                        for e in rec:
                            if e[0]=='inf': log.append((l,u,e)); done=True
                            elif e[2]>0 and e[3]>lo[j]: log.append((l,u,e)); lo[j]=min(e[3],hi[j])
                            elif e[2]<0 and e[3]<hi[j]: log.append((l,u,e)); hi[j]=max(e[3],lo[j])
                    if time.time()-tp>30: tp=time.time(); print('      ',g,'done',n,'of',len(js),'longest %.0fs'%slow,'steps',len(log),'left %.3f'%np.mean([(hi[j]-lo[j])/w0[j] for j in js]),'%.0fs'%(tp-t0),flush=True); save()
                    time.sleep(.004)
                pool.terminate()
            print('   ',g,'ranges left %.3f'%(np.mean([(hi[j]-lo[j])/w0[j] for j in js]) if js else 1),'longest %.0fs steps logged %d total %.0fs'%(slow,len(log),time.time()-t0),flush=True); save()
            if done: break
        if done: print('INFEASIBLE under the limit %.6f'%F.lim,'steps',len(log),'%.0fs'%(time.time()-t0)); break
        rel=np.mean([(hi[j]-lo[j])/w1[j] for j in bv if w1[j]>1e-6]); 
        if rel>.985: break
    if not done: o=root(); print('RESULT root %.4f'%o[1],'limit %.4f'%F.lim,'listed point inside',inside(),'%.0fs'%(time.time()-t0))
    pickle.dump({F.names[j]:(float(lo[j]),float(hi[j])) for j in bv},open('runs/w2/cbox_%s%s.pkl'%(nm,tag),'wb')); save()
