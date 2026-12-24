"""cesam4.py target seconds workers : cesam2cent as separable problem: min sum w log(w/c) s.t. linear rows, T=c*exp(s), Y=exp(u), s=e+u.
Branch on s and u.  Node bound: any row multipliers give sum over single variables of an exact 1-D minimum, so the bound is valid whatever the solver returns."""
import sys; A_=sys.argv; sys.argv=[A_[0]]; from wno import *; import scipy.sparse as sp,clarabel,heapq,time; from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
P=read('cesam2cent'); X=[solx(P,z) for z in readsol('cesam2cent').values()][0]; O=objective(P,X)
keep=[k for k in range(P.m) if k>=41]; used=sorted(set().union(*[rowvars(P,k) for k in keep])); lb={j:P.lb[j] for j in used}; ub={j:P.ub[j] for j in used}; prod={}; ex={}
for k in range(28): t=P.con[k]; T=next(j for j,c in P.J[k].items() if c); prod[t[1][1][1]]=(T,t[1][2][1])
for k in range(28,41): a=next(j for j,c in P.J[k].items() if c); t=P.con[k]; ex[a]=(-float(t[1][1]),t[2][1][1])
for k in range(87,126):
    e=next(j for j,c in P.J[k].items() if c==1 and not(P.lb[j]==0 and P.ub[j]==1)); cs=[float(c) for j,c in P.J[k].items() if c and j!=e]; lb[e]=max(lb.get(e,-1e99),-max(cs)); ub[e]=min(ub.get(e,1e99),-min(cs))
for k in range(41,50): Y,e=[j for j,c in sorted(P.J[k].items(),key=lambda q:-q[1]) if c]; lb[Y]=max(lb[Y],lb[e]+P.cl[k]); ub[Y]=min(ub[Y],ub[e]+P.cl[k]); assert lb[Y]>0
for k in range(68,83): T,e=[j for j,c in sorted(P.J[k].items(),key=lambda q:-q[1]) if c]; lb[T]=max(lb[T],lb[e]+P.cl[k]); ub[T]=min(ub[T],ub[e]+P.cl[k])
W={}
for t in P.obj[1:]: j=t[2][1]; W[j]=float(t[1][1][2][1][1])
cells=[(T,Y,)+ex[a] for a,(T,Y) in prod.items() if a in ex]; Ys=sorted({c[1] for c in cells}); ix={j:i for i,j in enumerate(used)}; nu=len(used); us={Y:nu+i for i,Y in enumerate(Ys)}; ss=[nu+len(Ys)+i for i in range(len(cells))]; N=nu+len(Ys)+len(cells)
rows=[({ix[j]:float(c) for j,c in P.J[k].items() if c},float(P.cl[k])) for k in keep]; assert all(P.cl[k]==P.cu[k] for k in keep)
rows+=[({ss[i]:1.,ix[e]:-1.,us[Y]:-1.},0.) for i,(T,Y,c,e) in enumerate(cells)]
curves=[(us[Y],ix[Y],1.) for Y in Ys]+[(ss[i],ix[T],c) for i,(T,Y,c,e) in enumerate(cells)]        # (argument, value, factor): value=factor*exp(argument)
L0=np.array([max(lb[j],-1e3) for j in used]+[math.log(lb[Y]) for Y in Ys]+[lb[e]+math.log(lb[Y]) for T,Y,c,e in cells]); U0=np.array([min(ub[j],1e3) for j in used]+[math.log(ub[Y]) for Y in Ys]+[ub[e]+math.log(ub[Y]) for T,Y,c,e in cells])
AE=sp.csr_matrix(([c for r,_ in rows for c in r.values()],([i for i,(r,_) in enumerate(rows) for _ in r],[j for r,_ in rows for j in r])),shape=(len(rows),N)); bE=np.array([b for _,b in rows]); wi=np.array([ix[j] for j in W]); wc=np.log(np.array([W[j] for j in W])); nw=len(wi); ca=np.array([c[0] for c in curves]); cv=np.array([c[1] for c in curves]); cf=np.array([c[2] for c in curves]); nc=len(curves); inc=set(cv)|set(ca)|set(wi); rest=np.array([v for v in range(N) if v not in inc])
AT=AE.T.tocsr(); Ad=AE.toarray()
def fbbt(l,u,ps=6):
    l=l.copy(); u=u.copy()
    for _ in range(ps):
        l0,u0=l.copy(),u.copy(); l[cv]=np.maximum(l[cv],cf*np.exp(l[ca])*(1-1e-12)); u[cv]=np.minimum(u[cv],cf*np.exp(u[ca])*(1+1e-12)); l[ca]=np.maximum(l[ca],np.log(l[cv]/cf)-1e-12); u[ca]=np.minimum(u[ca],np.log(u[cv]/cf)+1e-12)
        for r,b in rows:
            it=[(j,c,(c*l[j] if c>0 else c*u[j]),(c*u[j] if c>0 else c*l[j])) for j,c in r.items()]; mn=sum(q[2] for q in it); mx=sum(q[3] for q in it)
            for j,c,a,z in it:
                p=(b-(mn-a))/c; q=(b-(mx-z))/c
                if c<0: p,q=q,p
                u[j]=min(u[j],p+1e-11*(1+abs(p))); l[j]=max(l[j],q-1e-11*(1+abs(q)))
        if (l>u+1e-9).any(): return None
        if max((l-l0).max(),(u0-u).max())<1e-5: break
    return l,u
def dual(y,l,u):
    """y: multipliers of AE x = bE"""
    g=-(AT@y); val=float(y@bE); g_w=g[wi]-wc; x=np.clip(np.exp(-1-g_w),np.maximum(l[wi],0),u[wi]); f=np.where(x>0,x*np.log(np.maximum(x,1e-300)),0.)+g_w*x; val+=float(f.sum())
    a=g[cv]*cf; b=g[ca]; la,ua=l[ca],u[ca]; xs=np.where((a>0)&(b<0),np.log(np.maximum(-b,1e-300)/np.maximum(a,1e-300)),la); xs=np.clip(xs,la,ua); h=lambda x:a*np.exp(x)+b*x; val+=float(np.minimum(np.minimum(h(la),h(ua)),h(xs)).sum()); gr=g[rest]; val+=float(np.minimum(gr*l[rest],gr*u[rest]).sum()); return val-1e-11
def relax(l,u):
    # variables: x (N), t (nw)
    n=N+nw; I=sp.identity(N,format='csr'); la,ua=l[ca],u[ca]; ea,eb=cf*np.exp(la),cf*np.exp(ua); sl=np.where(ua-la>1e-12,(eb-ea)/np.maximum(ua-la,1e-300),ea)
    Ch=sp.csr_matrix((np.r_[np.ones(nc),-sl],(np.r_[np.arange(nc),np.arange(nc)],np.r_[cv,ca])),shape=(nc,N)); Z=lambda r: sp.csr_matrix((r,nw))
    fr=[]; fc=[]; fd=[]; b=[]; 
    for i,j in enumerate(wi): fr+=[3*i,3*i+1]; fc+=[N+i,j]; fd+=[1.,-1.]; b+=[0.,0.,1.]
    o=3*nw
    for i in range(nc): fr+=[o+3*i,o+3*i+2]; fc+=[ca[i],cv[i]]; fd+=[-1.,-1./cf[i]]; b+=[0.,1.,0.]
    A=sp.vstack([sp.hstack([AE,Z(len(rows))]),sp.hstack([I,Z(N)]),sp.hstack([-I,Z(N)]),sp.hstack([Ch,Z(nc)]),sp.csr_matrix((fd,(fr,fc)),shape=(3*(nw+nc),n))]).tocsc(); B=np.r_[bE,u,-l,ea-sl*la,b]; q=np.zeros(n); q[N:]=1.; q[wi]-=wc
    s=clarabel.DefaultSettings(); s.verbose=False; s.max_threads=1; R=clarabel.DefaultSolver(sp.csc_matrix((n,n)),q,A,B,[clarabel.ZeroConeT(len(rows)),clarabel.NonnegativeConeT(2*N+nc)]+[clarabel.ExponentialConeT()]*(nw+nc),s).solve(); return str(R.status),np.array(R.x)[:N],-np.array(R.z)[:len(rows)],R.obj_val
def node(a):
    l,u=a; r=fbbt(l,u)
    if r is None: return None
    l,u=r; st,x,y,v=relax(l,u)
    if 'nfeasible' in st:
        t=y/np.abs(y).max(); return ('inf?',st,l,u) 
    d=dual(y,l,u); gap=np.abs(x[cv]-cf*np.exp(x[ca])); wt=gap*np.abs((AT@y)[cv]); return d,v,st,l,u,x,wt
if __name__=='__main__':
    tgt,TL,NW=float(A_[1]),float(A_[2]),int(A_[3]); t=time.time(); x0=np.array([X[j] for j in used]+[math.log(X[Y]) for Y in Ys]+[X[e]+math.log(X[Y]) for T,Y,c,e in cells]); print('variables',N,'entropy terms',nw,'curves',nc,'rows',len(rows),'listed',O,'row error at listed',np.abs(AE@x0-bE).max(),'curve error',np.abs(x0[cv]-cf*np.exp(x0[ca])).max(),'objective',sum(x0[i]*(math.log(x0[i])-c) for i,c in zip(wi,wc) if x0[i]>0),'inside',bool(((x0>=L0-1e-9)&(x0<=U0+1e-9)).all()))
    r=node((L0,U0)); print('root',r[:3],'widths',np.round((r[4]-r[3])[ca],3),flush=True); H=[(r[0],0,r)]; cnt=1; done=1; odd=0
    with ProcessPoolExecutor(NW) as pool:
        R={}; lowR=lambda: min([H[0][0]] if H else [9.]+[]) 
        while (H or R) and time.time()-t<TL:
            while H and len(R)<3*NW:
                b,_,r=heapq.heappop(H); d,v,st,l,u,x,wt=r; w=(u-l)[ca]; i=int(np.argmax(wt+1e-9*w)); m=min(max(x[ca[i]],l[ca[i]]+.2*w[i]),u[ca[i]]-.2*w[i])
                for s_ in (0,1):
                    l2,u2=l.copy(),u.copy(); (u2 if s_==0 else l2)[ca[i]]=m; R[pool.submit(node,(l2,u2))]=b
            fin,_=wait(R,return_when=FIRST_COMPLETED)
            for f in fin:
                pb=R.pop(f); r=f.result(); done+=1
                if r is None: continue
                if r[0]=='inf?': odd+=1; continue
                if r[0]>=tgt: continue
                cnt+=1; heapq.heappush(H,(max(r[0],pb),cnt,r))
            if done%2000<len(fin): print('  nodes',done,'open',len(H)+len(R),'bound %.7f'%min([h[0] for h in H[:1]]+list(R.values())),'%.0fs'%(time.time()-t),flush=True)
    print('RESULT target',tgt,'nodes',done,'open',len(H)+len(R),'bound %.8f'%(min([h[0] for h in H[:1]]+list(R.values())) if H or R else tgt),'closed on solver infeasibility only',odd,'%.0fs'%(time.time()-t))
