from pool import *; import highspy,time,casadi as ca
def ones(lin): return [sorted(r) for r,l,u in lin if l==u==1 and set(r.values())=={1.}]
def lift(M,mp,v,f):                # full point of variant v from path/direct flows f (indexed by pq columns)
    P,g,fac,lin,W,Z=M[v]; x=np.zeros(P.n); gr=ones(lin); grp={j:k for k,r in enumerate(gr) for j in r}
    for k,val in f.items(): x[mp[v][k]]=val
    fr={}; fl={}
    for w in W:
        for a,b in fac[w]:
            if a not in grp or (b in grp): a,b=b,a
            assert a in grp and b not in grp; fr[a]=fr.get(a,0.)+x[w]; fl[b]=fl.get(b,0.)+x[w]
    for b,val in fl.items(): x[b]=val
    for r in gr:
        t=sum(fr.get(a,0.) for a in r)
        if t>1e-9: [x.__setitem__(a,fr.get(a,0.)/t) for a in r]
        else: x[r[0]]=1.
    return x
class Net:
    def __init__(s_,base):
        s_.base=base; s_.M,s_.mp=triple(base); P,g,fac,lin,W,Z=s_.M['pq']; s_.arcs,s_.qp,s_.L=topology(s_.M,s_.mp); s_.W,s_.Z,s_.g=W,Z,g; s_.col=W+Z; s_.pos={j:i for i,j in enumerate(s_.col)}; S=set(s_.col)
        rows=[(r,u) for r,l,u in lin if set(r)<=S and l<-1e300]; oth=[(r,l,u) for r,l,u in lin if not set(r)<=S and not l==u==1]; s_.other=len(oth); s_.A=sparse.csr_matrix(([c for r,u in rows for c in r.values()],([k for k,(r,u) in enumerate(rows) for _ in r],[s_.pos[j] for r,u in rows for j in r])),shape=(len(rows),len(s_.col))); s_.u=np.array([u for r,u in rows]); s_.c=g[s_.col]
        s_.Q=sorted(s_.qp); s_.Y=sorted({j for i,j in s_.arcs.values()}); s_.qi=np.array([s_.Q.index(s_.arcs[w][0]) for w in W]); s_.yi=np.array([s_.Y.index(s_.arcs[w][1]) for w in W]); s_.pl=np.array([s_.qp[q] for q in s_.Q]); s_.nw=len(W); s_.py=np.zeros(len(s_.Y),int); s_.py[s_.yi]=s_.pl[s_.qi]
    def fromlisted(s_,v):
        P=s_.M[v][0]; best=None
        for q in readsol(s_.base+v).values():
            x=np.array(solx(P,q)); f=np.array([x[s_.mp[v][j]] for j in s_.col])
            if violation(P,x)<1e-5 and (best is None or s_.c@f<s_.c@best): best=f
        return best
    def lp(s_,B,ub=None,n=None):       # flows = B*v, v>=0
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); A=(s_.A@B).tocsc(); n=B.shape[1]; lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=A.shape[0]; lp.col_cost_=np.asarray(B.T@s_.c).ravel(); lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,1e30); lp.row_lower_=np.full(A.shape[0],-1e30); lp.row_upper_=s_.u; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; H.passModel(lp); H.run(); v=np.array(H.getSolution().col_value); return B@v,H.getInfo().objective_function_value
    def alt(s_,f,it=30):
        nw,nz_=s_.nw,len(s_.Z); val=np.inf; I=sparse.identity(nz_)
        for k in range(it):
            for side in (0,1):
                a,b,pb,nb=(s_.qi,s_.yi,s_.py,len(s_.Y)) if side==0 else (s_.yi,s_.qi,s_.pl,len(s_.Q)); w=f[:nw]; num=np.bincount(a,w,len(s_.Q) if side==0 else len(s_.Y)); pa=s_.pl if side==0 else s_.py; tot=np.bincount(pa,num,s_.L); cnt=np.bincount(pa,minlength=s_.L); fr=np.where(tot[pa]>1e-9,num/np.maximum(tot[pa],1e-12),1./cnt[pa])
                B=sparse.block_diag([sparse.csr_matrix((fr[a],(np.arange(nw),b)),shape=(nw,nb)),I]).tocsc(); f2,v2=s_.lp(B)
                if v2<=val+1e-9: f=f2
            if v2>val-1e-6*abs(v2): val=min(val,v2); break
            val=v2
        return f,s_.c@f
    def nlp(s_,f,mu=None):
        if not hasattr(s_,'S'):
            q=ca.SX.sym('q',len(s_.Q)); y=ca.SX.sym('y',len(s_.Y)); z=ca.SX.sym('z',len(s_.Z)); w=ca.vertcat(*[q[int(a)]*y[int(b)] for a,b in zip(s_.qi,s_.yi)]); fl=ca.vertcat(w,z); A=ca.DM(s_.A.tocsc()); sm=[sum(q[int(i)] for i in np.where(s_.pl==l)[0]) for l in range(s_.L)]
            s_.S=ca.nlpsol('S','ipopt',{'x':ca.vertcat(q,y,z),'f':ca.dot(ca.DM(s_.c),fl)/1e3,'g':ca.vertcat(ca.mtimes(A,fl),*sm)},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.tol':1e-8,'ipopt.max_iter':400,'ipopt.bound_relax_factor':0.,'ipopt.mu_strategy':'adaptive'})
        w=f[:s_.nw]; num=np.bincount(s_.qi,w,len(s_.Q)); tot=np.bincount(s_.pl,num,s_.L); cnt=np.bincount(s_.pl,minlength=s_.L); q0=np.where(tot[s_.pl]>1e-9,num/np.maximum(tot[s_.pl],1e-12),1./cnt[s_.pl]); y0=np.bincount(s_.yi,w,len(s_.Y)); r=s_.S(x0=np.r_[q0,y0,f[s_.nw:]],lbx=0,ubx=np.r_[np.ones(len(s_.Q)),np.full(len(s_.Y)+len(s_.Z),1e4)],lbg=np.r_[np.full(len(s_.u),-1e30),np.ones(s_.L)],ubg=np.r_[s_.u,np.ones(s_.L)]); x=np.array(r['x']).ravel(); q,y,z=np.split(x,[len(s_.Q),len(s_.Q)+len(s_.Y)]); f=np.r_[q[s_.qi]*y[s_.yi],z]; return f,s_.c@f,s_.S.stats()['return_status']
if __name__=='__main__':
    for b in sys.argv[1:]:
        t0=time.time(); N=Net('pooling_spp'+b); out={}
        for v in('pq','tp','stp'):
            f=N.fromlisted(v)
            if f is None: continue
            f1,v1=N.alt(f); out[v]=(round(N.c@f,3),round(v1,3))
            if v1<(best[1] if 'best' in dir() and best[2]==b else 0): best=(f1,v1,b)
        f2,v2,st=N.nlp(best[0]); print(b,'other rows',N.other,out,'nlp',round(v2,3),st,'viol',max(0,(N.A@f2-N.u).max()),'%.0fs'%(time.time()-t0)); 
        if v2<best[1] and (N.A@f2-N.u).max()<1e-7: best=(N.alt(f2)[0],0,b)
        np.save('runs/pool_%s.npy'%b,best[0])
        for v in('pq','tp','stp'): x=lift(N.M,N.mp,v,dict(zip(N.col,best[0]))); P=N.M[v][0]; print('   ',v,objective(P,x),'viol %.1e'%violation(P,x))
