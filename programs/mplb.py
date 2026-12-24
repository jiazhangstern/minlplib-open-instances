"""per-pattern bound: is there a plan with profit rate > lam ?  maximise profit - lam*H (linear in H).  holding cost of product p >= HC*psi(d)*sum(gap^2), psi=d R/(R-d), gap = runs of slots in which no stage-2 unit is in state p."""
from mpl import *; import highspy
inf=highspy.kHighsInf; PR=(.15,.4,.65); DM=(50.,100.,250.)
class Inst:
    def __init__(s,nm):
        P,C,rate,tr,F,T_,amt,Jd,lin=data(nm); s.nm=nm; s.K=C['K']; s.U=C['U']; s.S1=C['S1']; s.S2=C['S2']; s.rate=rate; s.H0,s.H1=P.lb[C['H']],P.ub[C['H']]; s.tt=np.full((s.U,3,3),np.nan); s.tc=np.full((s.U,3,3),np.nan)
        for j,(u,k,t,c) in tr.items(): a,b=F[j][0]%3,T_[j][0]%3; s.tt[u,a,b]=t; s.tc[u,a,b]=c; assert F[j][0]//3==T_[j][0]//3==u
def cyc(K,maxT,all3=False):
    """slot states of one unit: list of tuples per slot: p (0..2) or (a,b) transition; every cyclic pattern with at most maxT transitions"""
    out=[] if all3 else [tuple([p]*K) for p in range(3)]
    for T in range(2,maxT+1):
        for pos in itertools.combinations(range(K),T):
            for seq in itertools.product(range(3),repeat=T):   # state after transition i
                if any(seq[i]==seq[(i+1)%T] for i in range(T)): continue
                if all3 and len(set(seq))<3: continue
                st=[None]*K
                for i,x in enumerate(pos): st[x]=(seq[i-1],seq[i])
                cur=seq[-1]
                for k in range(K):
                    if isinstance(st[k],tuple): cur=st[k][1]
                    else: st[k]=cur
                out.append(tuple(st))
    return out
class Pat:
    """LP for one pattern: tuple of unit slot-state tuples"""
    def __init__(s,I,pat):
        s.I=I; K=I.K; s.pat=pat; V=[];R=[]; v=lambda l,u,c=0.:(V.append((l,u,c)),len(V)-1)[1]; s.ok=True
        s.H=v(I.H0,I.H1); s.dl=[v(0,inf) for _ in range(K)]; s.D=[v(0,inf,PR[p]) for p in range(3)]; M=[v(0,inf,-MC) for p in range(3)]; s.h=[v(0,inf,-1.) for p in range(3)]; Jv=[[v(0,inf) for k in range(K)] for p in range(3)]; s.cost=0.
        pro=[[{} for k in range(K)] for p in range(3)]; con=[[{} for k in range(K)] for p in range(3)]
        for u in range(I.U):
            for k in range(K):
                st=pat[u][k]
                if isinstance(st,tuple): R.append((I.tt[u][st],inf,{s.dl[k]:1.})); s.cost+=I.tc[u][st]
                else: a=v(0,inf); R.append((0,inf,{s.dl[k]:1.,a:-1/I.rate[u,st]})); (pro if u in I.S1 else con)[st][k][a]=1.
        R.append((0,0,{s.H:-1.,**{d:1. for d in s.dl}}))
        for p in range(3):
            tot={a:1. for k in range(K) for a in con[p][k]}
            if not tot or not any(pro[p][k] for k in range(K)): s.ok=False; return
            R.append((0,0,{**tot,s.D[p]:-1.}))
            for k in range(K): J={Jv[p][k]:1.}; J[Jv[p][k-1]]=J.get(Jv[p][k-1],0)-1.; [J.__setitem__(a,-1.) for a in pro[p][k]]; [J.__setitem__(a,1.) for a in con[p][k]]; R.append((0,0,J)); R.append((0,inf,{M[p]:1.,Jv[p][k]:-1.}))
        # gaps
        s.g=[[] for _ in range(3)]; s.RR=[]; s.gmin=[]
        for p in range(3):
            on=[bool(con[p][k]) for k in range(K)]; s.RR.append(max(sum(I.rate[u,p] for u in I.S2 if I_is(pat[u][k],p)) for k in range(K))); k0=on.index(True); run=[]; gm=[]
            for q in range(1,K+1):
                k=(k0+q)%K
                if not on[k]: run.append(k)
                elif run: g=v(0,inf); y=v(0,inf); R.append((0,0,{g:-1.,**{s.dl[z]:1. for z in run}})); s.g[p].append((g,y)); gm.append(sum(max([I.tt[u][pat[u][z]] for u in I.S2 if isinstance(pat[u][z],tuple)]+[0.]) for z in run)); run=[]
            s.gmin.append(gm)
        s.V,s.R=V,R; s.nh=[]
        for p in range(3): s.nh.append(len(R)); R.append((-inf,inf,{s.h[p]:1.,**{y:-1. for g,y in s.g[p]},s.D[p]:-1.,s.H:1.}))
        s.nd=[]
        for p in range(3): s.nd.append(len(R)); R.append((0,inf,{s.D[p]:1.,s.H:-DM[p]})); R.append((-inf,0,{s.D[p]:1.,s.H:-1.}))
        for p in range(3):
            for g,y in s.g[p]:
                for f in (.05,.15,.3,.5,.75,1.): g0=f*I.H1; R.append((-g0*g0,inf,{y:1.,g:-2*g0}))
        h=s.L=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); n=len(V); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=len(R); lp.sense_=highspy.ObjSense.kMaximize; lp.col_cost_=np.array([a[2] for a in V],float); lp.col_lower_=np.array([a[0] for a in V],float); lp.col_upper_=np.array([a[1] for a in V],float); lp.row_lower_=np.array([a[0] for a in R],float); lp.row_upper_=np.array([a[1] for a in R],float); st=[0];ix=[];va=[]
        for l,u,J in R: ix+=J.keys(); va+=J.values(); st.append(len(ix))
        lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=np.array(st,dtype=np.int32); lp.a_matrix_.index_=np.array(ix,dtype=np.int32); lp.a_matrix_.value_=np.array(va,float); h.passModel(lp)
    def bound(s,lam,box,rounds=6,tol=1e-3):
        """box: d lo/hi (3), H lo/hi"""
        dl,dh,H0,H1=box; h=s.L; h.changeColBounds(s.H,H0,H1); h.changeColCost(s.H,-lam)
        for p in range(3):
            R=s.RR[p]; psi=dl[p]*R/(R-dl[p]); dp=(R/(R-dl[p]))**2; gm=list(s.gmin[p]); 
            if len(s.I.S2)==1: gm=[sum(gm)+sum(dl[q]*H0/s.RR[q] for q in range(3) if q!=p)]
            G0=sum(t*t for t in gm); c=HC*G0*dp/H1; k=s.nh[p]
            for g,y in s.g[p]: h.changeCoeff(k,y,-HC*psi)
            h.changeCoeff(k,s.D[p],-c); h.changeCoeff(k,s.H,c*dl[p]); h.changeRowBounds(k,0.,inf); h.changeCoeff(s.nd[p],s.H,-dl[p]); h.changeCoeff(s.nd[p]+1,s.H,-dh[p])
        for it in range(rounds):
            h.run(); st=h.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible: return -np.inf,None
            assert st==highspy.HighsModelStatus.kOptimal,(st,s.pat); val=h.getInfo().objective_function_value-s.cost
            if val<=0: return val,None
            x=np.array(h.getSolution().col_value); w=0
            for p in range(3):
                for g,y in s.g[p]:
                    if x[g]**2-x[y]>1e-6*s.I.H1**2: h.addRow(-x[g]**2,inf,2,np.array([y,g],dtype=np.int32),np.array([1.,-2*x[g]])); w+=1
            if not w: break
        return val,x
    def true_hold(s,x): 
        out=[]
        for p in range(3): d=x[s.D[p]]/x[s.H]; R=s.RR[p]; out.append(HC*d*R/(R-d)*sum(x[g]**2 for g,y in s.g[p]))
        return out
def I_is(st,p): return (not isinstance(st,tuple)) and st==p
def solve(I,pat,lam,maxn=4000):
    """returns (status, best relaxed value, nodes, x): 'pruned' or 'open' (relaxation itself attains more than lam)"""
    m=Pat(I,pat)
    if not m.ok: return 'infeasible',-np.inf,0,None
    dh=[min(sum(I.rate[u,p] for u in I.S2)*.98,m.RR[p]*.98) for p in range(3)]; st=[(list(DM),dh,I.H0,I.H1)]; n=0; best=(-np.inf,None)
    while st:
        b=st.pop(); v,x=m.bound(lam,b); n+=1
        if v<=0: continue
        t=m.true_hold(x); e=[t[p]-x[m.h[p]] for p in range(3)]; tv=v-sum(max(a,0) for a in e)
        if tv>best[0]: best=(tv,x)
        if tv>1e-6*lam*x[m.H]: return 'open',tv,n,x      # the relaxation really allows more
        if n>maxn: return 'limit',v,n,x
        p=int(np.argmax(e)); d=x[m.D[p]]/x[m.H]; dl,du,H0,H1=b
        if du[p]-dl[p]>1e-4*du[p]*0+1e-7 and (H1-H0)<.1*H1 or (du[p]-dl[p])/du[p]>(H1-H0)/H1: c=min(max(d,dl[p]+.15*(du[p]-dl[p])),du[p]-.15*(du[p]-dl[p])); a=list(du); a[p]=c; q=list(dl); q[p]=c; st+=[(dl,a,H0,H1),(q,du,H0,H1)]
        else: c=min(max(x[m.H],H0+.2*(H1-H0)),H1-.2*(H1-H0)); st+=[(dl,du,H0,c),(dl,du,c,H1)]
    return 'pruned',best[0],n,None
if __name__=='__main__':
    import time
    for nm in ('multiplants_stg1','multiplants_stg1a','multiplants_stg1b'):
        I=Inst(nm); P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:-objective(P,x) if violation(P,x)<1e-5 else 9e9),float); C=CFG[nm]; K=I.K; lam=objective(P,X); _,_,_,tr,F,T_,_,_,_=data(nm); y0=C['y0']; pat=[]
        for u in range(I.U):
            s=[]
            for k in range(K):
                on=[p for p in range(3) for base in (y0+(u*3+p)*K,) if X[base+k]>.5]; nid={'multiplants_stg1':217,'multiplants_stg1a':208,'multiplants_stg1b':233}[nm]
                on+=[p for p in range(3) for b in ([nid+(p*I.U+u)*K+k]) if X[b]>.5]; t=[(F[j][0]%3,T_[j][0]%3) for j in tr if tr[j][0]==u and tr[j][1]==k and X[j]>.5]; assert len(on)+len(t)==1,(nm,u,k,on,t); s.append(on[0] if on else t[0])
            pat.append(tuple(s))
        print(nm,'listed',lam,'pattern',pat); t0=time.time(); 
        for f in (1.,1.00005,1.001,1.01,1.02,1.05): r=solve(I,tuple(pat),lam*f); print('  is a rate of %.4f possible for the listed pattern in the relaxation?'%(lam*f),r[0],'%.4f'%r[1],'nodes',r[2],'%.2fs'%(time.time()-t0))
