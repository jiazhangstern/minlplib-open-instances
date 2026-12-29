"""Rounds of cuts at the root like cutroot.py, but the point that is cut off is the centre of the optimal face (interior point method without crossover), which helps when the LP has many optimal points.
cutrip.py INST CUT OUT SECONDS WORKERS [START]"""
import cutroot; from cutroot import *; import highspy
def lp(P,R,tol):
    """P: base problem without cuts, R: cuts; returns value, point, prices of the cuts"""
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('solver','ipm'); H.setOptionValue('run_crossover','off'); H.setOptionValue('ipm_optimality_tolerance',tol)
    M=P['M'].tocsr(); m0=M.shape[0]; n=M.shape[1]
    if R: A=sp.csr_matrix((np.concatenate([c[1] for c in R]),np.concatenate([c[0] for c in R]),np.cumsum([0]+[len(c[0]) for c in R])),shape=(len(R),n)); M=sp.vstack([M,A]).tocsr()
    L=highspy.HighsLp(); L.num_col_=n; L.num_row_=M.shape[0]; L.col_cost_=np.array(P['c'],float); L.col_lower_=np.zeros(n); L.col_upper_=np.array(P['ub'],float); L.row_lower_=np.r_[P['rl'],np.full(len(R),-inf)]; L.row_upper_=np.r_[P['ru'],[c[2] for c in R]]; L.a_matrix_.format_=highspy.MatrixFormat.kRowwise; L.a_matrix_.start_=M.indptr; L.a_matrix_.index_=M.indices; L.a_matrix_.value_=M.data
    H.passModel(L); H.run(); s=H.getSolution(); return H.getInfo().objective_function_value,np.array(s.col_value),np.array(s.row_dual)[m0:],str(H.getModelStatus())
if __name__=='__main__':
    b,CUT,out,TL,nw=sys.argv[1],float(sys.argv[2]),sys.argv[3],float(sys.argv[4]),int(sys.argv[5]); LMS=int(os.environ.get('LMS','4')); LMP=int(os.environ.get('LMP','4')); pp=cutpool.Pool(b,CUT,4); act=[]
    if len(sys.argv)>6: q=pickle.load(open(sys.argv[6],'rb')); pp.cuts=q['cuts']; act=list(q['base'])
    P=pp.P0; W=BB(P,'at'); base=dict(P); t0=time.time(); ts=tl=0.; last=0; H=[]; age={}
    tr=lambda C: addcuts(P,[(c['k'],c['v'],c['d']) for c in C])['cpool']          # to the columns of the LP
    TR=tr(pp.cuts); BEST={'b0':-43412.4118,'c0':-88125.0939,'c1':-104095.8354,'c3':-128022.2702}[b]
    with mp.Pool(nw,initializer=init,initargs=(b,)) as po:
        while True:
            t=time.time(); R=[TR[j] for j in act]; v,x,y,st=lp(P,R,float(os.environ.get('IPT','1e-6'))); assert v<=BEST+1e-3*abs(BEST),'the value is above the best known point: something is wrong'; H.append(v); tl+=time.time()-t
            for j,p in zip(act,y): age[j]=0 if p<-1e-6 else age.get(j,0)+1
            act=[j for j in act if age[j]<4]; pp.base=sorted(act)
            if time.time()-last>60: last=time.time(); print('  %.0fs round %d cuts %d in the LP %d bound %.2f %s separation %.0fs LP %.0fs'%(time.time()-t0,len(H)-1,len(pp.cuts),len(act),v,'' if 'kOptimal' in st else st,ts,tl),flush=True); cutpool.save(pp,out)
            if time.time()-t0>TL: break
            s_=set(act); C=[(c[1]@x[c[0]]-c[2],j) for j,c in enumerate(TR) if j not in s_]; old=[j for z,j in sorted(C,reverse=True) if z>.05][:200]
            t=time.time(); g=pp.full(W,x); J=[(g,l,None,LMP) for l in range(W.nL)]+[(g,l,(t_,),LMS) for l,t_ in pp.C.X if np.maximum(g[pp.C.ix[l,t_][0]],0).sum()>1e-2]; new=[c for c,_ in po.imap_unordered(job,J,chunksize=1) if c is not None and c['vio']>.02]; ts+=time.time()-t; k0=len(pp.cuts); new=[slimcert(c) for c in new]; pp.cuts+=new; TR+=tr(new); act+=old+list(range(k0,len(pp.cuts)))
            if not new and not old: print('no violated cut'); break
    cutpool.save(pp,out); print(b,'root value %.2f (interior point)'%H[-1],'rounds',len(H)-1,'cuts',len(pp.cuts),'in the LP',len(act),'%.0fs'%(time.time()-t0),flush=True)
