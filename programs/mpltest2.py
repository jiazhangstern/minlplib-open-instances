"""soundness of both relaxations: feasible plans of the ORIGINAL model (rows from the .nl file, checked with the .nl evaluator); random boxes that contain the plan; the relaxed optimum of profit-rho*H must be >= 0"""
from mplx import *; from mplb import Pat
nm,N,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g=np.random.default_rng(seed); I=Inst(nm); P,C,rate,tr,F,T_,amt,Jd,lin=data(nm); K,U=I.K,I.U; y0=C['y0']; nid={'multiplants_stg1':217,'multiplants_stg1a':208,'multiplants_stg1b':233}[nm]; PT=patterns(I)
if nm!='multiplants_stg1a': OP=[o[1] for o in pickle.load(open('runs/op/%s_open.pkl'%nm,'rb'))]
else: OP=PT
Hj=C['H']; t0=C['t0']; free={'multiplants_stg1':261,'multiplants_stg1a':249,'multiplants_stg1b':279}[nm]; trn={(tr[j][0],F[j][0]%3,T_[j][0]%3,tr[j][1]):j for j in tr}; NLr=[k for k in range(1,P.m) if P.con[k][0]!='n']; rowsJ=[Jd(k) for k in range(P.m)]; T0=time.time(); done=tried=b1=b2=0; vio=0.; w1=w2_=1e18; best=0
CL,CU=np.array(P.cl,float),np.array(P.cu,float)
while done<N and time.time()-T0<float(sys.argv[4]):
    tried+=1; pat=(OP if g.random()<.7 else PT); pat=pat[g.integers(len(pat))]; X=np.zeros(P.n)
    for u in range(U):
        for k in range(K): s=pat[u][k]; X[trn[(u,)+s+(k,)] if isinstance(s,tuple) else nid+(s*U+u)*K+k]=1
    m=Pat2(I,pat); base=np.array([max([I.tt[u][pat[u][k]] for u in range(U) if isinstance(pat[u][k],tuple)]+[0.]) for k in range(K)])
    if m.ok and g.random()<.8:   # slot lengths near a relaxed optimum, so that the plan is good
        dh=[r*.98 for r in m.RR]; b=(list(DM),dh,I.H0,I.H1,list(base),[I.H1]*K); m.setbox(b); v,x=m.bound(g.uniform(200,460),b[:4])
        if x is None: v,x=m.bound(1.,b[:4])
        if x is None: continue
        dl=np.maximum(base,x[1:1+K]*np.exp(g.normal(size=K)*g.choice([0,.02,.2]))+g.choice([0,.5])*g.random(K)); H=dl.sum(); dd=np.array([max(DM[p],x[m.D[p]]/x[m.H]*g.choice([1,1,.98,.9])) for p in range(3)])
    else: H=g.uniform(I.H0,I.H1); dl=base+(H-base.sum())*g.dirichlet(np.full(K,.8)); dd=np.array([50,100,g.uniform(250,700)])
    if not(I.H0<=H<=I.H1) or (dl<base-1e-12).any(): continue
    D=dd*H; h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); lo=np.array(P.lb,float); up=np.array(P.ub,float); tm=np.concatenate([[0],np.cumsum(dl)[:-1]])
    lo[y0:P.n]=np.where(up[y0:P.n]<=1,X[y0:P.n],lo[y0:P.n]); up[y0:P.n]=np.where(up[y0:P.n]<=1,X[y0:P.n],up[y0:P.n]); lo[C['D']:C['D']+3]=up[C['D']:C['D']+3]=D; lo[Hj]=up[Hj]=H; lo[t0:t0+K]=up[t0:t0+K]=tm; h.addVars(P.n,lo,up); cst=np.zeros(P.n)
    for p in range(3):
        for k in range(K): a,b_=p*K+k,p*K+(k+1)%K; cst[a]-=HC*dl[k]; cst[b_]-=HC*dl[k]
    for j,c in rowsJ[0].items():
        if j!=Hj+1: cst[j]-=c
    cst[Hj+1]=0; h.changeColsCost(P.n,np.arange(P.n,dtype=np.int32),cst); h.changeObjectiveSense(highspy.ObjSense.kMaximize); X2=np.zeros(P.n); X2[C['D']:C['D']+3]=D; X2[Hj]=H; X2[t0:t0+K]=tm; st=[0];ix=[];va=[];rl=[];ru=[]
    for k in range(1,P.m):
        if k==free: continue
        rhs=ev(P.con[k],X2,P) if P.con[k][0]!='n' else 0.; J=rowsJ[k]; ix+=J.keys(); va+=J.values(); st.append(len(ix)); rl.append(CL[k]-rhs); ru.append(CU[k]-rhs)
    h.addRows(len(rl),np.array(rl),np.array(ru),len(ix),np.array(st[:-1],dtype=np.int32),np.array(ix,dtype=np.int32),np.array(va,float)); h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: continue
    Y=np.array(h.getSolution().col_value); prof=h.getInfo().objective_function_value; rho=prof/H; Y[Hj+1]=rho; a,b_=P.cl[free],P.cu[free]; P.cl[free],P.cu[free]=-math.inf,math.inf; vio=max(vio,violation(P,Y)); P.cl[free],P.cu[free]=a,b_; done+=1; best=max(best,rho)
    if not m.ok: b1+=1; print('VIOLATION: pattern called infeasible',pat); continue
    for z in range(4):
        q=g.choice([.001,.03,.3,1.5]); dlo=[max(DM[p],dd[p]*(1-q*g.random())) for p in range(3)]; dhi=[min(m.RR[p]*.995,dd[p]*(1+q*g.random())+1e-9) for p in range(3)]; H0=max(I.H0,H*(1-q*g.random())); H1=min(I.H1,H*(1+q*g.random())+1e-9); A=[max(base[k],dl[k]-q*20*g.random()) for k in range(K)]; B=[dl[k]+q*20*g.random()+1e-9 for k in range(K)]
        if any(dd[p]>dhi[p] for p in range(3)): continue
        m.setbox((dlo,dhi,H0,H1,A,B)); v,x=m.bound(rho*(1-1e-9)-1e-3,(dlo,dhi,H0,H1)); w2_=min(w2_,v); b2+=v<-1e-2
    m1=Pat(I,pat); v,x=m1.bound(rho*(1-1e-9)-1e-3,(dlo,dhi,H0,H1)); w1=min(w1,v); b1+=v<-1e-2
print(nm,'plans',done,'(tried %d)'%tried,'best rate among them %.3f'%best,'largest violation of the plans in the original model %.1e'%vio,'| first relaxation wrongly below:',b1,'smallest margin %.3g'%w1,'| refined:',b2,'smallest margin %.3g'%w2_)
