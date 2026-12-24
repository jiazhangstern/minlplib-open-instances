"""waterful2: branch and bound of its own. Node = pipes fixed in/out, flow range per pipe, range of the source flow s1. Node LP: flow split over diameters v_e=q*x_e, loss h>=sum r_e(2t v_e-t^2 x_e), h<=sum r_e*hi*v_e, pump cost by planes.
Bounds are recomputed from the LP multipliers (safe up to rounding). python wfbb.py seconds workers tag [resume]"""
import sys,os,time,pickle,heapq,signal,multiprocessing as mp; from wful import *
FAC=float(os.environ.get('FAC','-9e-5')); UBEST=min(objective(P,np.array(solx(P,d),float)) for d in readsol('waterful2').values()); LIM=UBEST*(1+FAC); HCAP=15.25+UBEST/10.2/TD+.1; NT=7; TP=np.array([0,.04,.12,.25,.45,.7,1.]); QM=np.minimum(qm.max(1),TD); IJ=np.array(ARC); NCOL=12+56*16; Hlo=np.array([LB[HI(i)] for i in range(8)])
# columns: s1 s2 H0..H7 p1 p2 | per arc: z h x0..6 v0..6
cz=lambda a:12+16*a; ch=lambda a:13+16*a; cx=lambda a,e:14+16*a+e; cv=lambda a,e:21+16*a+e
def template():
    rows=[]; upd=[]                                                                  # upd: (row, col, kind, arc, e, k)
    row=lambda d,a,b: (rows.append((d,a,b)),len(rows)-1)[1]
    row({0:1.,1:1.},TD,TD); 
    for i in (0,1): row({10+i:1.,2+i:-1.,i:0.},0,INF); row({10+i:1.,2+i:-1.,i:-1.},0,INF)      # rows 1..4: pump planes, filled per node
    for a,(i,j) in enumerate(ARC):
        row({**{cx(a,e):1. for e in range(7)},cz(a):-1.},0,0); row({**{cv(a,e):1. for e in range(7)},**{cx(a,e):-qm[a,e] for e in range(7)}},-INF,0)
        for e in range(7): k=row({cv(a,e):1.,cx(a,e):-1.},-INF,0); upd.append((k,cx(a,e),0,a,e,0)); k=row({cv(a,e):1.,cx(a,e):-1.},0,INF); upd.append((k,cx(a,e),1,a,e,0))
        for t in range(NT):
            k=row({ch(a):1.,**{cv(a,e):-1. for e in range(7)},**{cx(a,e):1. for e in range(7)}},0,INF)
            for e in range(7): upd.append((k,cv(a,e),2,a,e,t)); upd.append((k,cx(a,e),3,a,e,t))
        k=row({ch(a):1.,**{cv(a,e):-1. for e in range(7)}},-INF,0); [upd.append((k,cv(a,e),4,a,e,0)) for e in range(7)]
        row({ch(a):1.,cz(a):-12.},-INF,0); row({2+i:1.,2+j:-1.,ch(a):-1.,cz(a):-12.},-12,INF); row({2+i:1.,2+j:-1.,ch(a):-1.,cz(a):12.},-INF,12)
        if i<j: row({2+i:1.,2+j:-1.},-12,12); row({cz(a):1.,cz(ARC.index((j,i))):1.},-INF,1)
    for i in range(8):
        d={}
        for a,(u,w) in enumerate(ARC):
            if i in (u,w): d.update({cv(a,e):1. if w==i else -1. for e in range(7)})
        if i<2: d[i]=1.
        row(d,D[i],D[i])
    for S in MN: row({cz(a):1. for a in S},2,INF)
    for i in range(2,8): row({cz(a):1. for a in range(56) if ARC[a][1]==i},1,INF)
    A=sp.csr_matrix((np.array([v for d,_,_ in rows for v in d.values()]),np.array([k for d,_,_ in rows for k in d]),np.cumsum([0]+[len(d) for d,_,_ in rows])),shape=(len(rows),NCOL)); return A,np.array([q[1] for q in rows],float),np.array([q[2] for q in rows],float),np.array(upd)
A0,RL0,RU0,UPD=template(); pos=lambda r_,c_:A0.indptr[r_]+int(np.nonzero(A0.indices[A0.indptr[r_]:A0.indptr[r_+1]]==c_)[0][0]); POS=np.array([pos(u[0],u[1]) for u in UPD]); KD,AR,EE,TT=UPD[:,2],UPD[:,3],UPD[:,4],UPD[:,5]; RR=r[AR,EE]; PP=[[(pos(1+2*i+k,2+i),pos(1+2*i+k,i)) for k in (0,1)] for i in (0,1)]
CC=np.zeros(NCOL); CC[0]=2.; CC[1]=1.7; CC[10]=CC[11]=10.2
for a in range(56): CC[14+16*a:21+16*a]=c[a]
ST={int(q):q for q in (highspy.HighsBasisStatus.kLower,highspy.HighsBasisStatus.kBasic,highspy.HighsBasisStatus.kUpper,highspy.HighsBasisStatus.kZero,highspy.HighsBasisStatus.kNonbasic)}
H=None; NLP=[0,0,0]
def lp(nd,basis=None):
    """returns (safe bound, x or None, basis)"""
    global H
    zl,zu,lo,hi,sa,sb=nd; A=A0.copy(); d=A.data; t=lo[AR]+(hi-lo)[AR]*TP[TT]; val=np.select([KD==0,KD==1,KD==2,KD==3,KD==4],[-hi[AR],-lo[AR],-2*t*RR,t*t*RR,-hi[AR]*RR]); d[POS]=val; rl,ru=RL0.copy(),RU0.copy(); s2a,s2b=TD-sb,TD-sa; H0=(6.5,3.25)
    for i,(u,w) in enumerate(((sa,sb),(s2a,s2b))):
        hm=HCAP-H0[i]; p,q=PP[i][0]; d[p]=-u; d[q]=0.; rl[1+2*i]=-u*H0[i]; p,q=PP[i][1]; d[p]=-w; d[q]=-hm; rl[2+2*i]=-w*H0[i]-w*hm          # p>=u(H-H0), p>=w(H-H0)+(s-w)hm
    L=np.zeros(NCOL); U=np.ones(NCOL); L[0],U[0],L[1],U[1]=sa,sb,s2a,s2b; L[2:10]=Hlo; U[2:10]=HCAP; U[10:12]=TD*HCAP
    cm=12+16*np.arange(56); L[cm]=zl; U[cm]=zu; U[cm+1]=12.*zu; 
    for e in range(7): U[cm+2+e]=zu; U[cm+9+e]=hi*zu
    if H is None: H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('presolve','off'); H.setOptionValue('solver','simplex'); H.setOptionValue('simplex_iteration_limit',20000)
    m=highspy.HighsLp(); m.num_col_=NCOL; m.num_row_=len(rl); m.col_cost_=CC; m.col_lower_=L; m.col_upper_=U; m.row_lower_=rl; m.row_upper_=ru; m.a_matrix_.format_=highspy.MatrixFormat.kRowwise; m.a_matrix_.start_=A.indptr; m.a_matrix_.index_=A.indices; m.a_matrix_.value_=d; H.passModel(m)
    if basis is not None: b=highspy.HighsBasis(); b.col_status=[ST[q] for q in basis[0].tolist()]; b.row_status=[ST[q] for q in basis[1].tolist()]; b.valid=True; H.setBasis(b)
    H.run(); st=H.getModelStatus(); NLP[0]+=1; NLP[1]+=max(0,H.getInfo().simplex_iteration_count)
    if st==highspy.HighsModelStatus.kInfeasible:
        q=H.getDualRay(); y=np.array(q[-1] if isinstance(q,tuple) else q,float)
        if len(y)==len(rl) and abs(y).max()>0:
            y/=abs(y).max()
            for y_ in (y,-y):
                z=np.where((y_>0)&(rl<=-INF),0,y_); z=np.where((z<0)&(ru>=INF),0,z); q_=-(A.T@z); g=np.where(z>0,z*np.where(rl<=-INF,0,rl),z*np.where(ru>=INF,0,ru)).sum()+np.where(q_>0,q_*L,q_*U).sum()
                if g>1e-9: return 1e30,None,None
        NLP[2]+=1; return 1e29,None,None                                                        # infeasible by the solver only: counted
    so=H.getSolution(); x=np.array(so.col_value); y=np.array(so.row_dual)
    if st!=highspy.HighsModelStatus.kOptimal or len(y)!=len(rl): return -1.,None,None
    z=np.where((y>0)&(rl<=-INF),0,y); z=np.where((z<0)&(ru>=INF),0,z); q_=CC-A.T@z; v=np.where(z>0,z*np.where(rl<=-INF,0,rl),z*np.where(ru>=INF,0,ru)).sum()+np.where(q_>0,q_*L,q_*U).sum(); b=H.getBasis(); return float(v),x,(np.array([int(q) for q in b.col_status],np.int8),np.array([int(q) for q in b.row_status],np.int8))
def true_cost(a,q,h):
    best=1e9; k=r[a]*q*q
    for e in range(7):
        if k[e]<=h+1e-12 and qm[a,e]>=q-1e-12: best=min(best,c[a,e])
        for f in range(e+1,7):
            l=0.
            if k[e]>h: l=max(l,(k[e]-h)/(k[e]-k[f]) if k[e]>k[f] else 2.)
            if qm[a,e]<q: l=max(l,(q-qm[a,e])/(qm[a,f]-qm[a,e]) if qm[a,f]>qm[a,e] else 2.)
            if l<=1: best=min(best,c[a,e]+l*(c[a,f]-c[a,e]))
    return best
def cands(nd,x):
    """places where the LP point is cheaper than the truth, largest first: (error, kind, arc, point)"""
    zl,zu,lo,hi,sa,sb=nd; E=[]; H_=x[2:10]; s=x[0]; pe=10.2*(s*(H_[0]-6.5)+(TD-s)*(H_[1]-3.25)-x[10]-x[11])
    for a in np.nonzero(x[12+16*np.arange(56)]>1e-7)[0]:
        a=int(a); z=x[cz(a)]; q=x[21+16*a:28+16*a].sum(); xs=x[14+16*a:21+16*a]; dH=H_[ARC[a][0]]-H_[ARC[a][1]]; rel=c[a]@xs
        if z<1-1e-6: E.append((min(300.,(true_cost(a,q,min(12.,max(dH,0.))) if q>1e-9 else c[a].min())-rel)+min(z,1-z)*5,'z',a,0.)); continue
        g=min(300.,true_cost(a,q,max(dH,0.))-rel); qn=np.sqrt(max(dH,0.)/r[a,0])                          # a pipe with head difference dH carries at least qn
        if q<qn-1e-9: g=max(g,min(100.,5.*(qn-q)/max(qn,1e-9)))
        w=hi[a]-lo[a]
        if g>1e-4 and w>1e-7: m=q if q>1e-9 else min(qn,hi[a]*.5); E.append((g,'q',a,float(min(max(m,lo[a]+.12*w),hi[a]-.12*w))))
    if pe>1e-4 and sb-sa>1e-6: w=sb-sa; E.append((pe*1.5,'s',0,float(min(max(s,sa+.2*w),sb-.2*w))))
    E.sort(key=lambda q:-q[0]); return E
def kids(nd,cd):
    _,k,a,m=cd; zl,zu,lo,hi,sa,sb=nd
    if k=='s': return (zl,zu,lo,hi,sa,m),(zl,zu,lo,hi,m,sb)
    if k=='z': u=zu.copy(); u[a]=0; l=zl.copy(); l[a]=1; u2=zu.copy(); u2[ARC.index(ARC[a][::-1])]=0; return (zl,u,lo,hi,sa,sb),(l,u2,lo,hi,sa,sb)
    h=hi.copy(); h[a]=m; l=lo.copy(); l[a]=m; return (zl,zu,lo,h,sa,sb),(zl,zu,l,hi,sa,sb)
def work(a):
    """depth first below one node for a while; returns open nodes, counts, points found"""
    v0,nd,bas,TM,K=a; t0=time.time(); NLP[:]=[0,0,0]; v,x,b=lp(nd,bas); v=max(v,v0); S=[(v,nd,x,b)]; n=0; done=[]; pts=[]; mn=1e30
    while S:
        if time.time()-t0>TM: break
        v,nd,x,b=S.pop(); 
        if v>=LIM: mn=min(mn,v); continue
        n+=1
        if x is None: done.append((v,nd,b)); continue                                       # solver trouble: back to the queue
        E=cands(nd,x)
        if not E: pts.append((v,nd,x)); continue
        best=None
        for cd in E[:K]:
            R=[]
            for q in kids(nd,cd): w,x1,b1=lp(q,b); R.append((max(w,v),q,x1,b1 if b1 is not None else b))
            g=sorted(min(w[0],LIM+1)-v for w in R); sc=max(g[0],1e-3)*max(g[1],1e-3)
            if best is None or sc>best[0]: best=(sc,R)
            if min(w[0] for w in R)>=LIM: break
        R=sorted(best[1],key=lambda q:-q[0])
        for q in R:
            if q[0]>=LIM: mn=min(mn,q[0])
            else: S.append(q)
    return [(v,nd,b) for v,nd,x,b in S]+done,n,list(NLP),pts,mn
def ini(): signal.signal(signal.SIGINT,signal.SIG_IGN)
if __name__=='__main__':
    TL,NW,tag=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; OUT='runs/w2/wfbb_%s.pkl'%tag; t0=time.time(); cnt=0; Q=[]; tot=[0,0,0,0]; PT=[]; MN_=1e30; K=int(os.environ.get('K','3')); rg=os.environ.get('S1')
    if 'resume' in sys.argv: q=pickle.load(open(OUT,'rb')); assert q['lim']==LIM; Q=q['Q']; tot=q['tot']; PT=q['PT']; MN_=q['mn']; cnt=len(Q)+1
    else:
        ed=np.linspace(*map(float,rg.split(',')[:2]),int(rg.split(',')[2])) if rg else np.linspace(0,Q1[1],26); nd0=[(np.zeros(56),np.ones(56),np.zeros(56),QM.copy(),float(a),float(b)) for a,b in zip(ed[:-1],ed[1:])]
        for nd in nd0: v,x,b=lp(nd); cnt+=1; Q.append((v,cnt,nd,b)); print('  start s1 %.3f..%.3f LP %.2f'%(nd[4],nd[5],v),end=';' if cnt%5 else '\n')
    heapq.heapify(Q); print('\nlimit %.6f best %.6f'%(LIM,UBEST),'open',len(Q),'%.1fs'%(time.time()-t0),flush=True); tp=ts=time.time()
    with mp.get_context('spawn').Pool(NW,ini) as pool:
        run=[]
        while (Q or run) and time.time()-t0<TL:
            while Q and len(run)<NW+1: v,_,nd,b=heapq.heappop(Q); run.append((v,nd,b,pool.apply_async(work,((v,nd,b,3. if len(Q)<200 else 12.,K),))))
            for q in [q for q in run if q[3].ready()]:
                run.remove(q); S,n,nl,p,mn=q[3].get(); tot[0]+=n; tot[1]+=nl[0]; tot[2]+=nl[1]; tot[3]+=nl[2]; PT+=p; MN_=min(MN_,mn)
                for v,nd,b in S: cnt+=1; heapq.heappush(Q,(v,cnt,nd,b))
                for w in p: print('  POINT',w[0],flush=True)
            if time.time()-tp>20: tp=time.time(); lo_=min([q[0] for q in run]+[Q[0][0] if Q else 1e30]); print('open',len(Q)+len(run),'bound %.3f'%lo_,'nodes',tot[0],'LPs',tot[1],'steps/LP %.0f'%(tot[2]/max(1,tot[1])),'unconfirmed',tot[3],'points',len(PT),'%.0fs'%(time.time()-t0),flush=True)
            if time.time()-ts>60: ts=time.time(); pickle.dump(dict(lim=LIM,Q=Q+[(v,-i-1,nd,b) for i,(v,nd,b,_) in enumerate(run)],tot=tot,PT=PT,mn=MN_),open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT)
            time.sleep(.005)
        Q+=[(v,-i-1,nd,b) for i,(v,nd,b,_) in enumerate(run)]; pool.terminate()
    pickle.dump(dict(lim=LIM,Q=Q,tot=tot,PT=PT,mn=MN_),open(OUT,'wb')); print('RESULT','CLOSED' if not Q and not PT else 'open %d'%len(Q),'bound %.6f'%(min([q[0] for q in Q]+[p[0] for p in PT]+[MN_])),'nodes',tot[0],'LPs',tot[1],'unconfirmed',tot[3],'points',len(PT),'%.0fs'%(time.time()-t0))
