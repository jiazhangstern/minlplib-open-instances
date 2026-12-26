"""python z/pw.py name seconds workers tag [from=tag0] : proof by pieces, branching on the ranges whose product errors carry the bound. Each worker takes one piece: relaxed solution, weights |multiplier| x |error|,
both halves of the best K ranges; an empty half is removed (step 'shv'), else the split with the best gains is made. Same file format as z/pc.py, replayed exactly by z/chkp.py. Env K, FAC."""
import signal; from shv import *; import shv
K=int(os.environ.get('K','6'))
def yini(nm): global S_; signal.signal(signal.SIGINT,signal.SIG_IGN); S_=Oc(nm,{}); S_.ST=0
def ev_(s,lo,hi,e): return (lo[s.bv].copy(),hi[s.bv].copy(),e)
def nz(y): i=np.nonzero(y)[0]; return i,y[i]
def ipx(F,lo_,hi_,tol,cross=False,tl=200.):
    """interior point on all rows without the cost limit: approximate solution, multipliers, bound recomputed from the multipliers (valid whatever the solver returns)"""
    A,rl,ru,lo,hi=F.data(lo_,hi_); ru=ru.copy(); ru[F.nr-1]=INF; sc=1/np.maximum(np.sqrt(np.asarray(abs(A).max(1).todense()).ravel()),1e-3); As=sp.csr_matrix(sp.diags(sc)@A); h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('solver','ipm'); h.setOptionValue('run_crossover','on' if cross else 'off'); h.setOptionValue('time_limit',tl)
    for o_ in ('ipm_optimality_tolerance','primal_feasibility_tolerance','dual_feasibility_tolerance'): h.setOptionValue(o_,tol)
    lp=highspy.HighsLp(); lp.num_col_=F.n; lp.num_row_=A.shape[0]; lp.col_cost_=F.c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=np.where(rl<=-INF,-INF,rl*sc); lp.row_upper_=np.where(ru>=INF,INF,ru*sc); lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=As.indptr; lp.a_matrix_.index_=As.indices; lp.a_matrix_.value_=As.data; h.passModel(lp); h.run(); q=h.getSolution(); x,y=np.array(q.col_value),np.array(q.row_dual)
    if len(x)!=F.n or len(y)!=len(rl) or not (np.isfinite(x).all() and np.isfinite(y).all()) or abs(y).max()<1e-12: return None
    y=y*sc; y=np.where((y>0)&(rl<=-INF),0,y); y=np.where((y<0)&(ru>=INF),0,y); r=F.c-A.T@y; v=np.where(y>0,y*np.where(rl<=-INF,0,rl),y*np.where(ru>=INF,0,ru)).sum()+np.where(r>0,r*lo,r*np.where(hi>=INF,2e7,hi)).sum(); return v,x,y
def score(F,lo,hi):
    k=F.nr-1; o=None
    for tol,cr in ((1e-6,False),(1e-5,False),(1e-7,True),(1e-4,False)):
        o_=ipx(F,lo,hi,tol,cr)
        if o_ is not None and (o is None or o_[0]>o[0]): o=o_
        if o is not None and o[0]>.99*F.lim: break
    if o is None: return None
    v,x,y=o; g=abs(x[F.z]-x[F.a]*x[F.b])*abs(y[F.nr:F.nr+4*F.p]).reshape(-1,4).sum(1); W=np.zeros(F.n); np.add.at(W,F.a,g); np.add.at(W,F.b,g); cert=None
    if v>F.lim*(1+1e-9): cert=y.copy(); cert[k]=-1.
    return v,x,W,cert
def work(a):
    path,l,u,vb,fac=a; s=S_; t0=time.time(); lo,hi=s.lo.copy(),s.hi.copy(); lo[s.bv]=l; hi[s.bv]=u; ev=[]; st=[]; b=vb; w00=np.maximum(s.hi-s.lo,1e-12)
    out=lambda how,sp=None: (path,how,ev,lo[s.bv].copy(),hi[s.bv].copy(),b,sp,st,time.time()-t0)
    for rd in range(4):
        r=score(s,lo,hi)
        if r is None: 
            v,y=s.ipmcost(lo,hi,tl=200.)
            if y is not None: ev.append(ev_(s,lo,hi,('inf',-1,0,0.,*nz(y)))); return out('closed')
            return out('failed')
        v,x,W,cert=r; b=max(b,v) if np.isfinite(b) else v
        if cert is not None: ev.append(ev_(s,lo,hi,('inf',-1,0,0.,*nz(cert)))); return out('closed')
        J=[int(j) for j in s.bv if W[j]>1e-4 and hi[j]-lo[j]>1e-4*w00[j]]; J.sort(key=lambda j:-W[j]*fac.get(j,1.)); best=(0.,None); cut=0
        for j in J[:K]:
            w=hi[j]-lo[j]; m=float(min(max(x[j],lo[j]+.12*w),hi[j]-.12*w)); V=[]
            for k in (0,1):
                p,q=lo.copy(),hi.copy(); (q if k==0 else p)[j]=m; v_,y=s.ipmcost(p,q)
                if y is not None:
                    if V and V[0]==INF: ev.append(ev_(s,p,q,('inf',-1,0,0.,*nz(y)))); return out('closed')        # the other half was removed just before: this half is all that is left
                    ev.append(ev_(s,p,q,('shv',j,1 if k==0 else -1,m,*nz(y)))); (lo if k==0 else hi)[j]=m; cut+=1; V.append(INF)
                    if k==1: V[1]=INF
                else: V.append(v_)
            if INF in V: st.append((j,None)); b=max(b,min(V)); continue
            g=[max(min(z,s.lim)-v,1e-4) for z in V]; st.append((j,min(g)/W[j])); sc=g[0]*g[1]
            if sc>best[0]: best=(sc,(j,m,V[0],V[1]),cut)
        if best[1] is not None and (min(best[1][2:])-v>.08*(s.lim-v) or cut==0 or rd==3):
            j,m,p,q=best[1]
            if lo[j]<m<hi[j]: return out('split',(j,m,max(p,b),max(q,b)))
        if cut==0 and best[1] is None: return out('failed')
    return out('again')
if __name__=='__main__':
    nm,TL,NW,tag=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; src=([z[5:] for z in sys.argv if z.startswith('from=')] or [tag])[0]; t0=time.time(); OUT='runs/w2/pc_%s%s.pkl'%(nm,tag); F=Oc(nm,{}); bv=F.bv
    q=pickle.load(open('runs/w2/pc_%s%s.pkl'%(nm,src),'rb')); assert q['lim']==F.lim,(q['lim'],F.lim); nodes=q['nodes']; T=[]
    for z in q['todo']+([q['cur']] if q.get('cur') else []): T.append(dict(path=z[0],l=z[1],u=z[2],cut=z[4],vb=float(z[5]),ev=list(z[6]) if len(z)>6 else []))
    fac=q.get('fac_',{}); run=[]; nd=0; print(nm,'limit %.8f'%F.lim,'pieces waiting',[(z['path'],round(z['vb'],4)) for z in T],flush=True)
    def save(): tmp=OUT+'.tmp'; pickle.dump(dict(name=nm,fac=FAC,lim=F.lim,lo0=F.lo[bv],hi0=F.hi[bv],bv=bv,nodes=nodes,todo=[(z['path'],z['l'],z['u'],None,z['cut'],z['vb'],z['ev']) for z in T+[r[0] for r in run]],cur=None,fac_=fac),open(tmp,'wb')); os.replace(tmp,OUT)
    with mp.get_context('spawn').Pool(NW,yini,(nm,)) as pool:
        while (T or run) and time.time()-t0<TL:
            T.sort(key=lambda z:(z.get('late',0),z['vb'])); assert not (T and T[0].get('late',0)>3),'a piece failed four times'
            while T and len(run)<NW: z=T.pop(0); run.append((z,pool.apply_async(work,((z['path'],z['l'],z['u'],z['vb'],dict(fac)),))))
            for r in [r for r in run if r[1].ready()]:
                run.remove(r); z=r[0]; path,how,ev,l,u,b,sp,st,dt=r[1].get(); nd+=1; z['ev']+=ev; z['l'],z['u'],z['vb']=l,u,b
                for j,g in st: fac[j]=.6*fac.get(j,1.)+.4*(1.5 if g is None else min(g,1.5))
                if how=='closed': nodes[path]=dict(ev=z['ev'],cut=z['cut'],closed=True)
                elif how=='split':
                    j,m,p,q_=sp; nodes[path]=dict(ev=z['ev'],cut=z['cut'],closed=False,split=(j,m))
                    for k,v in ((0,p),(1,q_)): l_,u_=l.copy(),u.copy(); i=int(np.nonzero(bv==j)[0][0]); (u_ if k==0 else l_)[i]=m; T.append(dict(path=path+str(k),l=l_,u=u_,cut=(j,-1 if k==0 else 1,m),vb=v,ev=[]))
                else: T.append(z); z['late']=z.get('late',0)+(how=='failed')
                op=T+[r_[0] for r_ in run]; print(path[-14:],len(path),how,'%.4f'%b,'steps',len(ev),(F.names[sp[0]],'at %.4g'%sp[1],'sides %.4f %.4f'%sp[2:]) if sp else '','| open',len(op),'lowest %.4f'%min([o['vb'] for o in op] or [F.lim]),'done',nd,'%.0fs/%.0fs'%(dt,time.time()-t0),flush=True); save()
            time.sleep(.05)
        pool.terminate()
    save(); print('RESULT','PROVED: all pieces closed under the limit %.8f'%F.lim if not T and not run else 'open %d'%(len(T)+len(run)),'pieces',len(nodes),'steps',sum(len(q['ev']) for q in nodes.values()),'%.0fs'%(time.time()-t0),flush=True)
