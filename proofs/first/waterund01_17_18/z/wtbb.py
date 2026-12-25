"""python wtbb.py name seconds workers [resume] : branch and bound on the tracer form (wtg.py), ranges from wtgo.py; branching on flows F[j,l], tracers y[o,j], concentrations C[j,k]; every node bound recomputed from the row multipliers"""
from wtgo import *; import wtg, heapq
class Fast:
    def __init__(s,nm,box):
        s.N=N=net(nm); s.T=N.UB*(1-1e-4); m=s.m=build(N,True,box=box,cap=CAP); k=m.n; pr=[(j,k['C',*q[1:2],q[3]],k['F',q[1],q[2]]) for q,j in k.items() if q[0]=='q']+[(j,k['y',q[1],q[2]],k['F',q[2],q[3]]) for q,j in k.items() if q[0]=='w']+[(j,k['y',q[1],q[2]],k['T',q[2]]) for q,j in k.items() if q[0]=='W']+[(j,k['C',q[1],q[2]],k['T',q[1]]) for q,j in k.items() if q[0]=='Q']; s.z,s.a,s.b=map(np.array,zip(*pr))
        s.st=wtg.build(N,True,box=box,cap=CAP,rows=False); A=s.st.mat(); s.nr=A.shape[0]; n=s.n=len(m.lo); p=len(pr); s.c=np.array(m.c); s.lo,s.hi=np.array(s.st.lo),np.array(s.st.hi); s.rl=np.array([r[1] for r in s.st.R]); s.ru=np.array([r[2] for r in s.st.R]); s.A=A
        s.bv=np.array(sorted(set(s.a)|set(s.b))); s.w0=np.maximum(s.hi-s.lo,1e-9); i=np.arange(p); s.I=np.concatenate([np.repeat(4*i+q,3) for q in range(4)]); s.J=np.concatenate([np.c_[s.z,s.a,s.b].ravel()]*4); s.p=p; s.names={j:q for q,j in k.items()}; s.x0=np.array(m.x)
        s.nn=np.r_[A.indptr[-1]+0]; s.h=None
    def data(s,lo,hi):
        la,ha,lb,hb=lo[s.a],hi[s.a],lo[s.b],hi[s.b]; o=np.ones(s.p); V=np.concatenate([np.c_[o,-lb,-la].ravel(),np.c_[o,-hb,-ha].ravel(),np.c_[o,-lb,-ha].ravel(),np.c_[o,-hb,-la].ravel()]); l=np.full(4*s.p,-INF); u=np.full(4*s.p,INF); l[0::4]=-la*lb; l[1::4]=-ha*hb; u[2::4]=-ha*lb; u[3::4]=-la*hb
        M_=sp.csr_matrix((V,(s.I,s.J)),shape=(4*s.p,s.n)); lo=lo.copy(); hi=hi.copy(); lo[s.z]=np.maximum(lo[s.z],la*lb); hi[s.z]=ha*hb; return sp.vstack([s.A,M_],format='csr'),np.r_[s.rl,l],np.r_[s.ru,u],lo,hi
    def solve(s,lo,hi,basis=None,c=None,tl=120.):
        A,rl,ru,lo,hi=s.data(lo,hi); c=s.c if c is None else c; h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',tl); lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=A.shape[0]; lp.col_cost_=c; lp.col_lower_=lo; lp.col_upper_=hi; lp.row_lower_=rl; lp.row_upper_=ru; lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; h.passModel(lp)
        if basis is not None:
            B=highspy.HighsBasis(); S=s.S if hasattr(s,'S') else None
            if S is None: s.S=S={int(q):q for q in (highspy.HighsBasisStatus.kLower,highspy.HighsBasisStatus.kBasic,highspy.HighsBasisStatus.kUpper,highspy.HighsBasisStatus.kZero,highspy.HighsBasisStatus.kNonbasic)}
            B.col_status=[S[q] for q in basis[0]]; B.row_status=[S[q] for q in basis[1]]; B.valid=True; h.setBasis(B)
        h.run(); st=h.modelStatusToString(h.getModelStatus()); 
        if st=='Infeasible':                                              # accepted only with a certificate checked here: y'Ax cannot reach the row side anywhere in the box
            try: q=h.getDualRay(); y=np.array(q[-1] if isinstance(q,tuple) else q,float)
            except Exception: y=np.zeros(0)
            hh=np.where(hi>=INF,2e7,hi)
            if len(y)==A.shape[0] and np.abs(y).max()>0:
                y=y/np.abs(y).max()
                for y_ in (y,-y):
                    z=np.where((y_>1e-12)&(rl<=-INF),0,y_); z=np.where((z<-1e-12)&(ru>=INF),0,z); z=np.where(abs(z)<1e-12,0,z); r=-(A.T@z); g=np.where(z>0,z*np.where(rl<=-INF,0,rl),z*np.where(ru>=INF,0,ru)).sum()+np.where(r>0,r*lo,r*hh).sum()
                    if g>1e-7: return 'Infeasible',INF,None,None,z,None
            return 'unproved',-INF,None,None,None,None
        so=h.getSolution(); y=np.array(so.row_dual)
        if len(y)!=A.shape[0]: return st,-INF,None,None,None,None
        y=np.where((y>0)&(rl<=-INF),0,y); y=np.where((y<0)&(ru>=INF),0,y); r=c-A.T@y; hh=np.where(hi>=INF,2e7,hi); v=np.where(y>0,y*np.where(rl<=-INF,0,rl),y*np.where(ru>=INF,0,ru)).sum()+np.where(r>0,r*lo,r*hh).sum(); b=h.getBasis()
        return st,v,np.array(so.col_value),r,y,(np.array([int(q) for q in b.col_status],dtype=np.int8),np.array([int(q) for q in b.row_status],dtype=np.int8))
G=None
def ini(nm,box): global G; G=Fast(nm,box)
def node(a):
    lo,hi,basis=a; s=G; t=time.time(); n=0; v=-INF
    for rep in range(3):
        st,v1,x,r,y,bs=s.solve(lo,hi,basis); n+=1
        if v1>=s.T: return None,(INF if v1>=INF else v1),n,time.time()-t
        if x is None: break
        v=max(v,v1); basis=bs; g=s.T-v1; ch=0.                                 # reduced costs: ranges that would cost more than the limit are dropped
        for j in s.bv:
            if r[j]>1e-9 and lo[j]+g/r[j]<hi[j]-1e-9: ch+=(hi[j]-lo[j]-g/r[j])/s.w0[j]; hi[j]=lo[j]+g/r[j]+1e-9
            elif r[j]<-1e-9 and hi[j]+g/r[j]>lo[j]+1e-9: ch+=(hi[j]-lo[j]+g/r[j])/s.w0[j]; lo[j]=hi[j]+g/r[j]-1e-9
        if ch<.3: break
    if x is None: j=max(s.bv,key=lambda j:(hi[j]-lo[j])/s.w0[j]); return (lo,hi,j,(lo[j]+hi[j])/2,None),v,n,time.time()-t
    e=np.abs(x[s.z]-x[s.a]*x[s.b]); w=np.abs(y[s.nr:].reshape(4,-1) if False else np.stack([y[s.nr+q::4] for q in range(4)])).sum(0); e=e*(w+1e-6*w.max()); sc=np.zeros(s.n); np.add.at(sc,s.a,e); np.add.at(sc,s.b,e); q_=s.bv; f=(hi[q_]-lo[q_])/s.w0[q_]; sq=sc[q_]*np.sqrt(np.clip(f,0,1))*(hi[q_]-lo[q_]>1e-6*(1+abs(hi[q_]))); j=int(q_[sq.argmax()]); 
    if sq.max()<=0: j=max(s.bv,key=lambda j:(hi[j]-lo[j])/s.w0[j])
    m=min(max(.6*x[j]+.4*(lo[j]+hi[j])/2,lo[j]+.15*(hi[j]-lo[j])),hi[j]-.15*(hi[j]-lo[j])); return (lo,hi,j,m,basis),v,n,time.time()-t
if __name__=='__main__':
    nm,TL,NW=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); t0=time.time(); SF='runs/w2/wtg_%s_box.pkl'%nm; box=pickle.load(open(SF,'rb')) if os.path.exists(SF) else hull(nm,net(nm)); s=Fast(nm,box); OUT='runs/w2/wtbb_%s.pkl'%nm
    t=time.time(); st,v,x,r,y,b=s.solve(s.lo,s.hi); print(nm,'limit %.6f'%s.T,'root %s safe %.4f'%(st,v),'%.0fs'%(time.time()-t),'point inside',bool(np.all(s.x0>=s.lo-1e-6) and np.all(s.x0<=s.hi+1e-6)),'vars',s.n,'products',s.p,flush=True); t=time.time(); st,v2,*_=s.solve(s.lo,s.hi,b); print('  same with basis %.4f %.1fs'%(v2,time.time()-t),flush=True)
    H=[(v,0,s.lo.copy(),s.hi.copy(),b)]; cnt=0; nd=done=lps=ninf=unp=0; tp=time.time(); br={}; ts=120
    if 'resume' in sys.argv and os.path.exists(OUT):
        H0,done,nd=pickle.load(open(OUT,'rb')); H=[]
        for q in H0:                                                  # the root ranges may be tighter now: every open box is cut with them; empty boxes hold no point under the limit
            l=np.maximum(q[2],s.lo); u=np.minimum(q[3],s.hi); bv=s.bv
            if (l[bv]>u[bv]+1e-6*(1+abs(u[bv]))).any(): done+=1; continue
            sw=l>u; mid=(l+u)/2; l=np.where(sw,mid,l); u=np.where(sw,mid,u); H.append((q[0],-1-len(H),l,u,q[4]))
        print('resumed',len(H),'of',len(H0),'open boxes after cutting with the root ranges')
    heapq.heapify(H)
    with mp.get_context('spawn').Pool(NW,ini,(nm,box)) as pool:
        run={}
        while (H or run) and time.time()-t0<TL:
            while H and len(run)<NW+2: v,_,l,u,bs=heapq.heappop(H); cnt+=1; run[cnt]=(v,l,u,bs,pool.apply_async(node,((l,u,bs),)))
            fin=[k for k in run if run[k][4].ready()]
            if not fin: time.sleep(.01); continue
            for k in fin:
                v0,_,_,_,r=run.pop(k); q,v,n,dt=r.get(); nd+=1; lps+=n
                if q is None: done+=1; ninf+=v>=INF; continue
                unp+=q[4] is None
                l,u,j,m_,bs=q; v=max(v,v0); br[s.names[j][0]]=br.get(s.names[j][0],0)+1
                for a in (0,1): l2,u2=l.copy(),u.copy(); (u2 if a==0 else l2)[j]=m_; cnt+=1; heapq.heappush(H,(v,cnt,l2,u2,bs))
            if time.time()-tp>45:
                tp=time.time(); lb=min([q[0] for q in H[:1]]+[q[0] for q in run.values()]+[s.T]); print('  nodes',nd,'open',len(H)+len(run),'closed',done,'(certified infeasible',ninf,') unresolved LPs',unp,'bound %.6f'%lb,'LPs',lps,'branched on',br,'%.0fs'%(time.time()-t0),flush=True)
                if time.time()-t0>ts: ts=time.time()-t0+240; pickle.dump((H+[(q[0],0,*q[1:4]) for q in run.values()],done,nd),open(OUT,'wb'))
        lb=min([q[0] for q in H]+[q[0] for q in run.values()]+[s.T]); pickle.dump((H+[(q[0],0,*q[1:4]) for q in run.values()],done,nd),open(OUT,'wb')); pool.terminate()
    print('certified infeasible',ninf,'unresolved',unp); print('RESULT',nm,'PROVED' if not H and not run else 'OPEN','bound %.6f'%lb,'limit %.6f'%s.T,'nodes',nd,'%.0fs'%(time.time()-t0))
