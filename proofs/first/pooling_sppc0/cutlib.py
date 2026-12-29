"""Cuts for one pool l and one terminal t of an spp instance.
Every feasible point has numbers x (flow l->t), q (mix of pool l, sums to 1), w_i = x q_i (path flows i->l->t) and v_i>=0 (everything else that source i sends to t, directly or through other pools) with
   x + sum v <= D_t (terminal),   sum_i G_ki (w_i + v_i) <= 0 for every quality row k of t,   w_i + v_i <= s_i (supply),   0 <= x <= X.
A cut  a.w + b.q + c.v <= d  is valid if [0,X] can be divided into intervals [x0,x1] and every interval has multipliers lam>=0, mu>=0, sig>=0 with
   c_i <= lam.G_i + mu + sig_i  for every source i,   and   x (a_i - lam.G_i - mu - sig_i) + b_i + mu D_t + sig.s <= d   for x=x0, x=x1 and every i of the pool
(for fixed multipliers the left side, summed with the weights q_i, bounds a.w+b.q+c.v, and it is linear in x)."""
import sys,os,json,time; import numpy as np, scipy.sparse as sp, highspy
inf=1e30; MS=highspy.HighsModelStatus
def load(b):
    av=sys.argv; sys.argv=['x',b]; sys.path.insert(0,os.environ.get('NETDIR',os.path.dirname(os.path.abspath(__file__)))); from net import get
    N=get(b); from gs import G; a=G(b); sys.argv=av; A=N.A.tocsr(); nS,nL,nT=a.nS,a.nL,a.nT; I=np.r_[a.aq[N.qi,0],a.az[:,0]]; L=np.r_[a.aq[N.qi,1],np.full(a.nz,-1)]; T=np.r_[a.ay[N.yi,1],a.az[:,1]]; Q=[[] for _ in range(nT)]
    for r in range(nS+nL+nT,A.shape[0]):
        j=A.indices[A.indptr[r]:A.indptr[r+1]]; g=np.full(nS,np.nan); g[I[j]]=A.data[A.indptr[r]:A.indptr[r+1]]; t=set(T[j].tolist()); assert len(t)==1 and N.u[r]==0; t=t.pop(); s=np.zeros(nS); s[np.unique(I[T==t])]=1
        g=np.where(np.isnan(g),0.,g); Q[t].append(g)
    return dict(b=b,N=N,A=A,u=np.asarray(N.u,float),c=np.asarray(N.c,float),I=I,L=L,T=T,nS=nS,nL=nL,nT=nT,nw=N.nw,n=len(I),Q=[np.array(q) for q in Q],su=np.asarray(a.D['su'],float),tu=np.asarray(a.D['tu'],float),pc=np.asarray(a.D['pc'],float))
class Sep:
    """separation LP of one arc (l,t); X: largest flow"""
    def __init__(s,D,l,t,X,G=16,supply=True):
        s.D,s.l,s.t,s.X=D,l,t,float(X); s.il=np.unique(D['I'][(D['L']==l)]); s.il=np.unique(D['I'][(D['L']==l)&(D['T']==t)]); s.src=np.unique(D['I'][(D['T']==t)&(D['L']!=l)]); Q=D['Q'][t]; k=np.where((Q[:,np.union1d(s.il,s.src)]>0).any(1))[0]; s.Q=Q[k]; s.k=k; s.G=G; s.supply=supply; s.grid=np.linspace(0,s.X,G+1); s.dt=D['tu'][t]
    def solve(s,w,q,v,grid=None):
        """w,q: per source of the pool; v: dict source -> flow (only positive ones).  returns (violation, cut) """
        g=s.grid if grid is None else grid; ng=len(g)-1; ni=len(s.il); vj=np.array(sorted(v),int); nv=len(vj); K=len(s.Q); D=s.D; sup=[i for i in range(ni) if D['su'][s.il[i]]<s.X+sum(v.values())+1e9] if s.supply else []; ns=len(sup); nr=K+1+ns
        # columns: per interval p(i,lower end), p(i,upper end), v(j)
        nc=2*ni+nv; x0=np.repeat(g[:-1],ni); R=[];C=[];V=[]
        def put(r,c,v_): R.append(np.asarray(r).ravel()); C.append(np.asarray(c).ravel()); V.append(np.asarray(v_,float).ravel())
        gg=np.arange(ng); Qi=s.Q[:,s.il]; Qv=s.Q[:,vj] if nv else np.zeros((K,0)); top=2*ni+nv+1
        for e in (0,1):
            xx=g[e:ng+e]; col=(gg[:,None]*nc+e*ni+np.arange(ni)[None])          # ng x ni
            put(np.tile(np.arange(ni),(ng,1)),col,np.repeat(xx[:,None],ni,1)); put(np.tile(ni+np.arange(ni),(ng,1)),col,np.ones((ng,ni))); put(np.full((ng,ni),2*ni+nv),col,np.ones((ng,ni)))
            rk=top+gg[:,None,None]*nr+np.arange(K)[None,:,None]; put(np.broadcast_to(rk,(ng,K,ni)),np.broadcast_to(col[:,None,:],(ng,K,ni)),xx[:,None,None]*Qi[None]); put(np.repeat((top+gg*nr+K)[:,None],ni,1),col,np.repeat((xx-s.dt)[:,None],ni,1))
            for a_,i in enumerate(sup):
                put(np.repeat((top+gg*nr+K+1+a_)[:,None],ni,1),col,-D['su'][s.il[i]]+xx[:,None]*(np.arange(ni)[None]==i))
        if nv:
            col=gg[:,None]*nc+2*ni+np.arange(nv)[None]; put(np.tile(2*ni+np.arange(nv),(ng,1)),col,np.ones((ng,nv))); put(np.broadcast_to(top+gg[:,None,None]*nr+np.arange(K)[None,:,None],(ng,K,nv)),np.broadcast_to(col[:,None,:],(ng,K,nv)),np.broadcast_to(Qv[None],(ng,K,nv))); put(np.repeat((top+gg*nr+K)[:,None],nv,1),col,np.ones((ng,nv)))
            for a_,i in enumerate(sup):
                j=np.where(vj==s.il[i])[0]
                if len(j): put(top+gg*nr+K+1+a_,gg*nc+2*ni+j[0],np.ones(ng))
        n0=ng*nc; m=top+ng*nr; h=2*ni+nv; put(np.r_[np.arange(h),np.arange(h)],n0+np.arange(2*h),np.r_[np.ones(h),-np.ones(h)]); cst=np.r_[np.ones(ni),np.full(ni,s.X),np.ones(nv)]; n=n0+2*h
        A=sp.csc_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(m,n)); A.eliminate_zeros(); A.sort_indices(); rhs=np.r_[w,q,[v[int(j)] for j in vj],1.]
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=m; lp.col_cost_=np.r_[np.zeros(n0),cst,cst]; lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,inf); lp.row_lower_=np.r_[rhs,np.full(ng*nr,-inf)]; lp.row_upper_=np.r_[rhs,np.zeros(ng*nr)]; lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; H.passModel(lp); H.run()
        if H.getModelStatus()!=MS.kOptimal: return None
        ob=H.getInfo().objective_function_value; y=np.array(H.getSolution().row_dual); xs=np.array(H.getSolution().col_value)[:n0].reshape(ng,nc); th=xs[:,:2*ni].sum(1); s.info=(m,n,H.getInfo().simplex_iteration_count)
        al,be,ga,de=y[:ni],y[ni:2*ni],y[2*ni:2*ni+nv],-y[2*ni+nv]; M=np.maximum(-y[top:].reshape(ng,nr),0); lam,mu,sg=M[:,:K],M[:,K],M[:,K+1:]
        S=np.zeros((ng,D['nS']))
        for a_,i in enumerate(sup): S[:,s.il[i]]=sg[:,a_]
        return ob,dict(l=s.l,t=s.t,a=al,b=be,d=de,grid=g,lam=lam,mu=mu,sig=S,th=th,vj=vj,ga=ga)
    def finish(s,c,D=None):
        """c for every source from the multipliers (largest allowed), d from the end points: the cut as proved by its multipliers"""
        D=s.D; Gm=c['lam']@s.Q+c['mu'][:,None]+c['sig']; cv=Gm[:,s.src].min(0); bd=c['mu']*s.dt+c['sig']@D['su']; g=c['grid']; f=c['a'][None]-Gm[:,s.il]; d=max(float((x[:,None]*f+c['b'][None]+bd[:,None]).max()) for x in (g[:-1],g[1:])); c['c']=cv; c['d']=d; return c

class Cutter:
    """finds violated cuts at a point x = (path flows, direct flows, mixes q(l,i) in sorted order)"""
    def __init__(s,D,lim=None,G=20,supply=True):
        s.D=D; I,L,T,nw,n=(D[k] for k in ('I','L','T','nw','n')); s.QP=sorted({(int(l),int(i)) for l,i in zip(L[:nw],I[:nw])}); s.qi={k:j for j,k in enumerate(s.QP)}; s.nq=len(s.QP); s.X={(int(l),int(t)):min(D['pc'][l],D['tu'][t]) for l,t in set(zip(L[:nw].tolist(),T[:nw].tolist()))}
        for l,t,u in (lim or []): s.X[l,t]=min(s.X[l,t],u)
        s.S={}; s.ix={}; s.nsolve=0
        for (l,t),X in s.X.items(): q=Sep(D,l,t,X,G,supply); q.il=np.array([i for l2,i in s.QP if l2==l]); s.S[l,t]=q; s.ix[l,t]=(np.where((L==l)&(T==t))[0],np.where((T==t)&(L!=l))[0],np.array([n+s.qi[l,int(i)] for i in q.il]))
    def arc(s,x,l,t,tol=1e-3,dev=1e-3):
        D=s.D; p,o,jq=s.ix[l,t]; w=np.maximum(x[p],0); f=w.sum()
        if f<1e-4: return None
        q=np.maximum(x[jq],0); q=q/q.sum(); S=s.S[l,t]; W=np.zeros(D['nS']); W[D['I'][p]]=w; W=W[S.il]
        if abs(W-f*q).max()<dev*(1+f*.01): return None
        vs=np.bincount(D['I'][o],np.maximum(x[o],0),D['nS']); vv={int(i):float(vs[i]) for i in np.where(vs>1e-7)[0]}; z=S.solve(W,q,vv); s.nsolve+=1
        if z is None or z[0]<tol*(1+f*.01): return None
        ob,c=z; S.finish(c); I=D['I']; A=np.zeros(D['nS']); A[S.il]=c['a']; C=np.zeros(D['nS']); C[S.src]=c['c']; k=np.r_[p,o,jq]; v=np.r_[A[I[p]],C[I[o]],c['b']]; m=abs(v)>1e-9
        c.update(k=k,v=v,ob=ob,vio=float(v@x[k]-c['d'])); return c
    def all(s,x,tol=1e-3,dev=1e-3):
        R=[]
        for l,t in s.X:
            c=s.arc(x,l,t,tol,dev)
            if c is not None and c['vio']>tol*.5: R.append(c)
        return R
def pack(c): return {k:c[k] for k in ('l','t','a','b','c','d','grid','lam','mu','sig','k','v')}
