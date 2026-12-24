"""qbb.py name eps seconds workers [obbt rounds] : branch and bound for problems whose only nonlinearities are products x_i*x_j.
relaxation: McCormick for every product + rows (variable)*(linear equality) whenever all products needed exist or are few; ranges tightened under the cost limit T=UB-eps*|UB|;
branching only on a cover of the products.  Every LP bound is recomputed from its multipliers (weak duality with the variable ranges)."""
import sys,time,json,heapq,collections,math,os,pickle; from show import *; import numpy as np, scipy.sparse as sp, highspy, multiprocessing as mp
INF=np.inf
def quad(e,sg=1.,o=None):
    o={} if o is None else o; t=e[0]
    if t=='n': o[()]=o.get((),0)+sg*float(e[1])
    elif t=='v': o[(e[1],)]=o.get((e[1],),0)+sg
    elif t=='neg': quad(e[1],-sg,o)
    elif t in('+','sum'): [quad(a,sg,o) for a in (e[1] if isinstance(e[1],list) else e[1:])]
    elif t=='-': quad(e[1],sg,o); quad(e[2],-sg,o)
    elif t=='*':
        a,b=quad(e[1]),quad(e[2])
        for i,c in a.items():
            for j,d in b.items(): k=tuple(sorted(i+j)); o[k]=o.get(k,0)+sg*c*d
    else: raise ValueError(t)
    return o
class Q:
    def __init__(s,nm,eps,rlt=1):
        P=s.P=read(nm); X=min([np.array(solx(P,z),float) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 9e99); s.X=X; s.UB=objective(P,X); s.T=s.UB-eps*abs(s.UB); assert not P.int
        lb,ub=np.array(P.lb,float),np.array(P.ub,float); lb[lb<-1e19]=-INF; ub[ub>1e19]=INF; rows=[]
        for k in range(P.m):
            r={}; c0=0.
            for m,c in (quad(P.con[k]) if P.con[k] else {}).items():
                if m==(): c0+=c
                else: r[m]=r.get(m,0)+c
            for j,c in P.J[k].items():
                if c: r[(j,)]=r.get((j,),0)+float(c)
            r={m:c for m,c in r.items() if c}; a,b=float(P.cl[k])-c0,float(P.cu[k])-c0; a=-INF if a<-1e19 else a; b=INF if b>1e19 else b
            if len(r)==1 and len(next(iter(r)))==1:
                (j,),c=next(iter(r.items())); l,u=(a/c,b/c) if c>0 else (b/c,a/c); lb[j]=max(lb[j],l); ub[j]=min(ub[j],u)
            elif r: rows.append((r,a,b))
        ob=quad(P.obj) if getattr(P,'obj',None) else {}; s.c0=ob.pop((),0.)
        for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)):
            if c: ob[(j,)]=ob.get((j,),0)+float(c)
        s.n0=P.n
        s.base=list(rows)
        if os.environ.get('PQ'): from poolpq import pq; lb,ub,rows,ob,s.X,s.n0,s.names=pq(P,lb,ub,rows,ob,X)
        if os.environ.get('WAT'):
            from waterpq import ext; rows=s.rrlt(rows,int(os.environ.get('RLT','2'))); lb,ub,rows,ob,s.X,s.n0,s.names=ext(P,lb,ub,rows,ob,X,int(os.environ['WAT']))
        if os.environ.get('REC'): from recip import rec; lb,ub,rows,ob,s.X,s.n0=rec(lb,ub,rows,ob,s.X,s.n0,int(os.environ['REC']))
        s.obj=ob; pr={m for r,_,_ in rows for m in r if len(m)==2}|{m for m in ob if len(m)==2}
        # redundant rows: variable * linear equality
        lin=[(r,a) for r,a,b in rows if a==b and all(len(m)==1 for m in r)]; nb=collections.defaultdict(set)
        for i,j in pr: nb[i].add(j); nb[j].add(i)
        s.nr=getattr(s,'pre',0)
        if rlt and not os.environ.get('WAT'):
            for v in list(nb):
                for r,a in lin:
                    vs=[m[0] for m in r]; have=[u for u in vs if u in nb[v]]
                    if len(have)>=2 and len(vs)-len(have)<=(rlt-1)*3:
                        q={tuple(sorted((v,u))):c for (u,),c in r.items()}; 
                        if a: q[(v,)]=-a
                        rows.append((q,0.,0.)); pr|={m for m in q if len(m)==2}; s.nr+=1
        # finite ranges by propagation
        for _ in range(100):
            ch=False
            for r,a,b in rows:
                if any(len(m)!=1 for m in r): continue
                for (j,),c in r.items():
                    lo=sum((d*lb[m[0]] if d>0 else d*ub[m[0]]) for m,d in r.items() if m!=(j,)); hi=sum((d*ub[m[0]] if d>0 else d*lb[m[0]]) for m,d in r.items() if m!=(j,))
                    l,u=((a-hi)/c,(b-lo)/c) if c>0 else ((b-lo)/c,(a-hi)/c)
                    if np.isfinite(l) and l>lb[j]+1e-7*(1+abs(l)): lb[j]=l-1e-9*(1+abs(l)); ch=True
                    if np.isfinite(u) and u<ub[j]-1e-7*(1+abs(u)): ub[j]=u+1e-9*(1+abs(u)); ch=True
            if not ch: break
        s.lb,s.ub=lb,ub; s.pr=sorted(pr); s.col={(j,):j for j in range(s.n0)}; s.col.update({m:s.n0+k for k,m in enumerate(s.pr)}); s.n=s.n0+len(s.pr); s.pi=np.array([m[0] for m in s.pr]); s.pj=np.array([m[1] for m in s.pr])
        R,C,V,a_,b_=[],[],[],[],[]
        for k,(r,a,b) in enumerate(rows):
            for m,c in r.items(): R.append(k);C.append(s.col[m]);V.append(c)
            a_.append(a);b_.append(b)
        k=len(rows); s.c=np.zeros(s.n)
        for m,c in ob.items(): s.c[s.col[m]]+=c; R.append(k);C.append(s.col[m]);V.append(c)
        a_.append(-INF);b_.append(s.T-s.c0+1e-9*abs(s.T)); s.m0=k+1; s.A0=sp.csr_matrix((V,(R,C)),(s.m0,s.n)); s.a0,s.b0=np.array(a_),np.array(b_)
        # cover of the products, dearest savings first: variables occurring in most products
        E=set(s.pr); cov=[]; 
        while E:
            cnt=collections.Counter(v for m in E for v in set(m)); v=max(cnt,key=lambda v:(cnt[v],-v)); cov.append(v); E={m for m in E if v not in m}
        s.cov=cov
    def rrlt(s,rows,rlt):
        pr={m for r,_,_ in rows for m in r if len(m)==2}; nb=collections.defaultdict(set); [ (nb[i].add(j),nb[j].add(i)) for i,j in pr ]; add=[]
        for v in list(nb):
            for r,a,b in rows:
                if a!=b or any(len(m)!=1 for m in r): continue
                vs=[m[0] for m in r]; have=[u for u in vs if u in nb[v]]
                if len(have)>=2 and len(vs)-len(have)<=(rlt-1)*3:
                    q={tuple(sorted((v,u))):c for (u,),c in r.items()}; 
                    if a: q[(v,)]=-a
                    add.append((q,0.,0.))
        s.pre=len(add); return list(rows)+add
    def lp(s,l,u):
        """matrix with McCormick rows for the box, row scaling by range"""
        i,j=s.pi,s.pj; K=len(i); w=np.arange(s.n0,s.n); li,ui,lj,uj=l[i],u[i],l[j],u[j]; sc=1/np.maximum(1.,np.maximum(np.maximum(abs(li),abs(ui)),np.maximum(abs(lj),abs(uj)))); R=np.arange(K)
        def f(p,q,o): return sp.csr_matrix((np.concatenate([sc,-sc*q,-sc*p]),(np.concatenate([R,R,R]),np.concatenate([w,i,j]))),(K,s.n)),-sc*p*q   # w - q x_i - p x_j  vs  -p q
        F=[f(li,lj,1),f(ui,uj,1),f(ui,lj,-1),f(li,uj,-1)]; A=sp.vstack([s.A0]+[a for a,_ in F]).tocsr(); I=np.full(K,INF); return A,np.concatenate([s.a0,F[0][1],F[1][1],-I,-I]),np.concatenate([s.b0,I,I,F[2][1],F[3][1]])
    def wb(s,l,u):
        i,j=s.pi,s.pj; q=np.stack([l[i]*l[j],l[i]*u[j],u[i]*l[j],u[i]*u[j]]); lo,hi=q.min(0),q.max(0); d=i==j; lo=np.where(d&(l[i]<=0)&(u[i]>=0),0,lo); e=1e-12*(1+np.maximum(abs(lo),abs(hi))); return np.concatenate([l,lo-e]),np.concatenate([u,hi+e])
class LP:
    def __init__(s,q,l,u):
        s.q=q; s.A,s.a,s.b=q.lp(l,u); s.L,s.U=q.wb(l,u); s.At=s.A.T.tocsr(); h=s.h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',60.)
        m=highspy.HighsLp(); A=s.A.tocsc(); m.num_col_,m.num_row_=A.shape[1],A.shape[0]; m.col_cost_=np.zeros(A.shape[1]); m.col_lower_=s.L; m.col_upper_=s.U; m.row_lower_=s.a; m.row_upper_=s.b; m.a_matrix_.format_=highspy.MatrixFormat.kColwise; m.a_matrix_.start_=A.indptr; m.a_matrix_.index_=A.indices; m.a_matrix_.value_=A.data; h.passModel(m); s.idx=np.arange(A.shape[1],dtype=np.int32); s.nlp=0
    def solve(s,c):
        """min c.x ; returns a lower bound re-derived from the row multipliers alone (+inf when infeasible with a checked ray), and x"""
        h=s.h; h.changeColsCost(len(c),s.idx,c); h.run(); s.nlp+=1; st=h.getModelStatus(); sol=h.getSolution(); y=np.array(sol.row_dual)
        if st==highspy.HighsModelStatus.kInfeasible:
            r=h.getDualRay(); 
            if r[1]:
                y=np.array(r[2]) if len(r)>2 else np.zeros(len(s.a))
                for g in (y,-y):
                    v=s.low(np.zeros(len(c)),g)
                    if v>1e-9*max(1,abs(g).max()): return INF,None
            h.setOptionValue('presolve','off'); h.clearSolver(); h.run(); h.setOptionValue('presolve','choose'); st=h.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible:
                r=h.getDualRay()
                if r[1]:
                    for g in (np.array(r[2]),-np.array(r[2])):
                        if s.low(np.zeros(len(c)),g)>1e-9*max(1,abs(g).max()): return INF,None
            s.bad=getattr(s,'bad',0)+1; return -INF,None
        if st!=highspy.HighsModelStatus.kOptimal or len(y)!=len(s.a): return -INF,None
        return s.low(c,y),np.array(sol.col_value)
    def low(s,c,y):
        y=y.copy(); y[(y>0)&~np.isfinite(s.a)]=0; y[(y<0)&~np.isfinite(s.b)]=0; r=c-s.At@y; return float(np.where(y>0,y*np.where(np.isfinite(s.a),s.a,0),y*np.where(np.isfinite(s.b),s.b,0)).sum()+np.where(r>0,r*s.L,r*s.U).sum())
def tight(q,l,u,vs,rounds,minred=.1):
    """range tightening under the cost limit; returns None when the box is proved empty"""
    l,u=l.copy(),u.copy(); n=0; v=-INF; x=None
    for rd in range(rounds):
        M=LP(q,l,u); v,x=M.solve(q.c); n+=1
        if v+q.c0>=q.T: return None,None,INF,None,n+M.nlp
        w0=u-l; order=sorted(vs,key=lambda j:-(u[j]-l[j])/max(1e-9,q.ub[j]-q.lb[j]))
        for j in order:
            if u[j]-l[j]<1e-7*(1+abs(u[j])): continue
            c=np.zeros(q.n)
            for sg in (1.,-1.):
                if x is not None and ((sg>0 and x[j]<=l[j]+1e-3*(u[j]-l[j])) or (sg<0 and x[j]>=u[j]-1e-3*(u[j]-l[j]))): continue
                c[:]=0; c[j]=sg; b,xx=M.solve(c)
                if b==INF: return None,None,INF,None,n+M.nlp
                e=1e-9*(1+abs(b)) if np.isfinite(b) else 0
                if sg>0 and b-e>l[j]: l[j]=b-e
                if sg<0 and -b+e<u[j]: u[j]=-b+e
            if l[j]>u[j]: return None,None,INF,None,n+M.nlp
        n+=M.nlp; red=max(((w0[j]-(u[j]-l[j]))/w0[j] for j in vs if w0[j]>1e-6),default=0)
        if red<minred: break
    M=LP(q,l,u); v,x=M.solve(q.c)
    if v+q.c0>=q.T: return None,None,INF,None,n+1
    return l,u,v+q.c0,x,n+1
def score(q,l,u,x):
    e=abs(x[q.n0:]-x[q.pi]*x[q.pj]); s=collections.defaultdict(float); cs=set(q.cov)
    for k,(i,j) in enumerate(q.pr):
        v=e[k]*q.wt[k]
        for t in {i,j}&cs: s[t]+=v
    return s
def _ini(nm,eps,rlt): global Q_; Q_=Q(nm,eps,rlt); weights(Q_)
def weights(q): q.wt=1/np.maximum(1e-9,(q.ub[q.pi]-q.lb[q.pi])*(q.ub[q.pj]-q.lb[q.pj]))
def _node(a):
    l,u,vs,rd=a; q=Q_; t=time.time(); l,u,v,x,n=tight(q,l,u,vs,rd,.2)
    if l is None: return None,INF,None,n,time.time()-t
    if x is None:                                  # LP not resolved: keep the parent's bound, split the widest range
        j=max(q.cov,key=lambda j:(u[j]-l[j])/max(1e-9,q.ub[j]-q.lb[j])); return (l,u,j,(l[j]+u[j])/2),-INF,None,n,time.time()-t
    s=score(q,l,u,x); s={j:z for j,z in s.items() if u[j]-l[j]>1e-7*(1+abs(u[j]))}
    if not s or max(s.values())<1e-12: j=max(q.cov,key=lambda j:(u[j]-l[j])/max(1e-9,q.ub[j]-q.lb[j])); 
    else: j=max(s,key=lambda j:s[j]*((u[j]-l[j])/(q.ub[j]-q.lb[j]))**.5)
    m=min(max(x[j],l[j]+.2*(u[j]-l[j])),u[j]-.2*(u[j]-l[j])); return (l,u,j,m),v,x,n,time.time()-t
if __name__=='__main__':
    nm,eps,TL,NW=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); RD=int(sys.argv[5]) if len(sys.argv)>5 else 6; rlt=int(os.environ.get('RLT','1')); t0=time.time(); q=Q(nm,eps,rlt); weights(q); SF='runs/qbb_%s%s.pkl'%(nm,'_pq' if os.environ.get('PQ') else '')
    print(nm,'UB %.8g target %.8g variables %d products %d rows %d (added %d) cover %d'%(q.UB,q.T,q.n0,len(q.pr),q.m0,q.nr,len(q.cov)),'unbounded',sum(1 for j in range(q.n0) if not np.isfinite(q.lb[j]+q.ub[j])),flush=True)
    inv=max(max(q.lb-q.X[:q.n0]),max(q.X[:q.n0]-q.ub)); Z_=np.concatenate([q.X,q.X[q.pi]*q.X[q.pj]]); r_=q.A0@Z_; print('rows at the listed point: worst relative excess %.1e'%max(np.max((q.a0-r_)/(1+abs(q.A0)@abs(Z_))),np.max((r_-q.b0)[:-1]/(1+abs(q.A0)@abs(Z_))[:-1]))); print('listed point outside the starting ranges by %.1e'%inv)
    if 'resume' in sys.argv and os.path.exists(SF): H,done,nd=pickle.load(open(SF,'rb')); H=[(h[0],-1-i_,h[2],h[3]) for i_,h in enumerate(H)]; print('resumed',len(H),'open')
    else:
        l,u=q.lb,q.ub; M=LP(q,l,u); v,x=M.solve(q.c); print('root %.6f'%(v+q.c0),flush=True); allv=[j for j in range(q.n0) if any(j in m for m in q.pr)]
        for r in range(RD):
            w=u-l; l1,u1,v,x,n=tight(q,l,u,allv,1)
            if l1 is None: print('CLOSED at the root'); print('RESULT',nm,'PROVED bound %.8f'%q.T); sys.exit()
            l,u=l1,u1; print('  round',r,'bound %.6f'%v,'mean range left: all %.3f cover %.3f'%(np.mean([(u[j]-l[j])/max(1e-9,q.ub[j]-q.lb[j]) for j in allv]),np.mean([(u[j]-l[j])/max(1e-9,q.ub[j]-q.lb[j]) for j in q.cov])),n,'LPs %.0fs'%(time.time()-t0),flush=True)
            if max((w[j]-(u[j]-l[j]))/max(w[j],1e-9) for j in allv)<.03: break
        H=[(v,0,l,u)]; done=0; nd=0
    ALL=os.environ.get('ALLV'); vs=q.cov if not ALL else [j for j in range(q.n0) if any(j in m for m in q.pr)]; cnt=len(H); tp=time.time(); lps=0; busy=0; vol=lambda l,u:0
    with mp.get_context('spawn').Pool(NW,_ini,(nm,eps,rlt)) as pool:
        run={}; H.sort(key=lambda z:z[0]); heapq.heapify(H)
        while (H or run) and time.time()-t0<TL:
            while H and len(run)<NW*2:
                v,_,l,u=heapq.heappop(H); cnt+=1; run[cnt]=(v,l,u,pool.apply_async(_node,((l,u,vs,2),)))
            fin=[k for k in run if run[k][3].ready()]
            if not fin: time.sleep(.005); continue
            for k in fin:
                v0,_,_,r=run.pop(k); nb,v,x,n,dt=r.get(); nd+=1; lps+=n; busy+=dt
                if nb is None: done+=1; continue
                l,u,j,m=nb; v=max(v,v0)
                for a in (0,1):
                    l2,u2=l.copy(),u.copy(); (u2 if a==0 else l2)[j]=m; cnt+=1; heapq.heappush(H,(v,cnt,l2,u2))
            if time.time()-tp>60: tp=time.time(); lo=min([h[0] for h in H[:1]]+[r[0] for r in run.values()]+[q.T]); print('  nodes',nd,'open',len(H)+len(run),'closed',done,'bound %.6f'%lo,'LPs',lps,'%.0f ms/node'%(1e3*busy/nd),'%.0fs'%(tp-t0),flush=True); pickle.dump((H+[(r[0],0,r[1],r[2]) for r in run.values()],done,nd),open(SF,'wb'))
        lo=min([h[0] for h in H]+[r[0] for r in run.values()]+[q.T]); pickle.dump((H+[(r[0],0,r[1],r[2]) for r in run.values()],done,nd),open(SF,'wb')); pool.terminate()
    print('RESULT',nm,'PROVED' if not H and not run else 'OPEN','bound %.8f'%lo,'target %.8f'%q.T,'nodes',nd,'open',len(H)+len(run),'%.0fs'%(time.time()-t0),flush=True)
