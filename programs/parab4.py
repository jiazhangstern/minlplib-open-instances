"""parabol_p, step 3: alternate (a) LP ranges for all 192 boundary states with the cutoff cost<=UB (tangent cuts of the convex minorant), (b) Shor dual with range multipliers nu_i (v_i-l_i)(h_i-v_i)>=0."""
import textwrap,highspy; src=open('parab3.py').read().split("import textwrap;")[0]; exec(src); from cvxopt import matrix,solvers; solvers.options.update(show_progress=False,abstol=1e-9,reltol=1e-9,feastol=1e-9,maxiters=80)
UB=float(X[ob]); inf=highspy.kHighsInf; l=np.full(N,-1.5); u_=np.full(N,1.5); l[:len(z['lo'])]=z['lo']; u_[:len(z['hi'])]=z['hi']; pts=[v0,np.zeros(N)]
def gval(v,U_): return v@Q@v+q@v+c0+w2@U_**2+w1@U_
def lp(lo,hi):
    """rows kept in dense form so that every LP value can be re-derived from the duals"""
    A=[];rl=[];ru=[]
    def add(l_,r,h_): A.append(r); rl.append(l_); ru.append(h_)
    e=np.eye(2*N)
    for i in range(N):
        r=np.zeros(2*N); r[:N]=L[i]; r[N+i]=1; add(-c[i],r,1-c[i]); add(-inf,e[N+i]-(lo[i]+hi[i])*e[i],-lo[i]*hi[i])
        for a in np.linspace(lo[i],hi[i],5): add(-a*a,e[N+i]-2*a*e[i],inf)
    add(-inf,np.r_[h.astype(float),np.zeros(N)],-h0+1e-9)
    for v in pts: add(*cutrow(v,v**2))
    return A,rl,ru,np.r_[lo,np.zeros(N)],np.r_[hi,np.maximum(lo**2,hi**2)]
def cutrow(v,s):
    U_=s+L@v+c; gu=2*w2*U_+w1; gv=2*Q@v+q+L.T@gu; return -inf,np.r_[gv,gu],UB+1e-7-(gval(v,U_)-gv@v-gu@s)
def safe(cost,A,rl,ru,cl,cu,y):
    """min cost.x over rl<=Ax<=ru, cl<=x<=cu is at least this, for ANY y (Neumaier-Shcherbina)"""
    y=np.where((y>0)&(rl==-inf),0,np.where((y<0)&(ru==inf),0,y)); d=cost-y@A; return float(np.sum(np.where(y>0,y*np.where(rl==-inf,0,rl),y*np.where(ru==inf,0,ru)))+np.sum(np.minimum(d*cl,d*cu))-1e-9)
def work(a):
    lo,hi,idx=a; A,rl,ru,cl,cu=lp(lo,hi); H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.setOptionValue('primal_feasibility_tolerance',1e-9); H.setOptionValue('dual_feasibility_tolerance',1e-9); ar=np.arange(2*N,dtype=np.int32)
    for j in range(2*N): H.addVar(cl[j],cu[j])
    def put(r,l_,h_): z=np.nonzero(r)[0]; H.addRow(l_,h_,len(z),z.astype(np.int32),r[z])
    for r,l_,h_ in zip(A,rl,ru): put(r,l_,h_)
    out=[];bad=0
    for i in idx:
        R_=[]
        for s in (1,-1):
            co=np.zeros(2*N); co[i]=s; H.changeColsCost(2*N,ar,co); best=-inf
            for t in range(8):
                H.run(); S=H.getSolution(); w_=np.array(S.col_value); An=np.array(A); f=safe(co,An,np.array(rl),np.array(ru),cl,cu,np.array(S.row_dual)); ob_=H.getInfo().objective_function_value
                if abs(f-ob_)>1e-5: bad+=1; H.clearSolver(); H.run(); S=H.getSolution(); w_=np.array(S.col_value); f=safe(co,An,np.array(rl),np.array(ru),cl,cu,np.array(S.row_dual))
                best=max(best,f); v,sq=w_[:N],w_[N:]
                if gval(v,sq+L@v+c)<=UB+1e-5: break
                k_=cutrow(v,sq); A.append(k_[1]); rl.append(k_[0]); ru.append(k_[2]); put(k_[1],k_[0],k_[2])
            R_.append(best)
        out.append((i,R_[0],-R_[1]))
    return out,bad
def rng_(lo,hi,pool,nw=4):
    lo2,hi2=lo.copy(),hi.copy(); bad=0
    for o,b in pool.map(work,[(lo,hi,list(range(a,N,2*nw))) for a in range(2*nw)]):
        bad+=b
        for i,a,z_ in o: lo2[i]=max(lo[i],a); hi2[i]=min(hi[i],z_)
    return lo2,hi2,bad
def dual(lo,hi):
    # order: lam(free) a b t nu mu g ;  nu_i (v_i-l)(h-v_i)>=0 is SUBTRACTED: +nu v^2 - nu(l+h) v + nu l h
    n=5*N+2; K=N+1; ix=lambda k,i:k*N+i; G=np.zeros((K*K,n)); C=np.zeros((K,K)); C[:N,:N]=Q; C[:N,N]=C[N,:N]=q/2; C[N,N]=c0; SC=1e3
    for i in range(N):
        E=np.zeros((K,K)); E[i,i]=1; E[:N,N]=E[N,:N]=L[i]/2; E[N,N]=c[i]; G[:,i]=-E.ravel(); E=np.zeros((K,K)); E[i,i]=1; E[i,N]=E[N,i]=-(lo[i]+hi[i])/2; E[N,N]=lo[i]*hi[i]; G[:,ix(4,i)]=-E.ravel()
    E=np.zeros((K,K)); E[:N,N]=E[N,:N]=h/2; E[N,N]=h0; G[:,5*N]=-E.ravel(); G[K*K-1,5*N+1]=1; blk=[G*SC]; hh=[C.ravel()*SC]
    for i in range(N):
        g=np.zeros((4,n)); g[1:3,ix(0,i)]=.5; g[1:3,ix(1,i)]=-.5; g[1:3,ix(2,i)]=.5; g[3,ix(1,i)]=1; g[3,ix(3,i)]=1; blk.append(g*SC); hh.append(np.array([w2[i],w1[i]/2,w1[i]/2,0])*SC)
    co=np.zeros(n); co[-1]=-1; co[3*N:4*N]=-1; js=list(range(N,3*N))+list(range(4*N,5*N))+[5*N]; Gl=np.zeros((len(js),n)); Gl[range(len(js)),js]=-1
    s=solvers.conelp(matrix(co),matrix(np.vstack([Gl]+blk)),matrix(np.concatenate([np.zeros(len(js))]+hh)),{'l':len(js),'q':[],'s':[K]+[2]*N}); x=np.array(s['x']).ravel(); return s['status'],bound(x[:N],np.maximum(x[4*N:5*N],0),max(x[5*N],0),lo,hi)
def bound(lam,nu,mu,lo,hi):      # rigorous up to rounding for ANY lam, nu>=0, mu>=0: exact minimum over v and over each control
    H=Q+np.diag(lam+nu); e=np.linalg.eigvalsh(H)[0]; sh=max(0.,1e-9-e); nu=nu+sh; H=Q+np.diag(lam+nu); g_=q+L.T@lam+mu*h-nu*(lo+hi); vs=-np.linalg.solve(2*H,g_); k0=c0+c@lam+mu*h0+nu@(lo*hi); p=w1-lam; ub=np.where(w2>0,np.clip(-p/(2*np.maximum(w2,1e-300)),0,1),(p<0)*1.); return k0+g_@vs/2+np.minimum(np.minimum(w2*ub**2+p*ub,0),w2+p).sum(),lam,nu,mu,np.linalg.eigvalsh(H)[0]
if __name__=='__main__':
    import multiprocessing as mp; pool=mp.get_context('fork').Pool(4)
    for rd in range(5):
        l,u_,bad=rng_(l,u_,pool); print('round',rd,'solver answers rejected by the dual check',bad,'range width max %.4f mean %.4f'%((u_-l).max(),(u_-l).mean()),'margin of the known solution %.2e'%min((v0-l).min(),(u_-v0).min()),'%.0fs'%(time.time()-t0),flush=True); assert (v0>=l-1e-7).all() and (v0<=u_+1e-7).all(); np.savez('runs/parab4_rng.npz',l=l,u=u_)
        st,(b,lam,nu,mu,e)=dual(l,u_); print('   dual',st,'bound',b,'UB',UB,'rel gap %.2e'%((UB-b)/UB),'min eig %.1e'%e,'%.0fs'%(time.time()-t0),flush=True); np.savez('runs/parab4_%d.npz'%rd,lam=lam,nu=nu,mu=mu,l=l,u=u_,b=b)
        if (UB-b)/UB<9e-5: print('CLOSED'); break
