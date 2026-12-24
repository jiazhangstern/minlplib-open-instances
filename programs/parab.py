"""parabol_p: eliminate the linear heat equation.  Variables v = 192 boundary states; min v'Qv+q'v+c0  s.t. 0 <= v_i^2+l_i'v+c_i <= 1,  h'v+h0<=0.  Shor dual as an LMI of order 193."""
import sys,time; from show import *; import scipy.sparse as sp,scipy.sparse.linalg as sla; t0=time.time()
P=read('parabol_p'); X=np.array(min([solx(P,z) for z in readsol('parabol_p').values()],key=lambda x:objective(P,x))); U=[j for j in range(P.n) if P.ub[j]==1.0]; ob=next(iter(P.g)); us=set(U); rows=[{t:float(c) for t,c in full_poly(P,k).items()} for k in range(P.m)]
bk=[k for k in range(1,P.m) if any(len(t)==2 for t in rows[k])]; lk=[k for k in range(1,P.m-1) if k not in set(bk)]; V=[next(t[0] for t in rows[k] if len(t)==2) for k in bk]; N=len(V); vi={j:i for i,j in enumerate(V)}; W=[j for j in range(P.n) if j not in us and j!=ob and j not in vi]; wi={j:i for i,j in enumerate(W)}; assert N==192 and len(W)==len(lk) and all(P.lb[j]==-np.inf and P.ub[j]==np.inf for j in V+W)
def split(r):
    a=np.zeros(N); i=[];d=[]; c=r.get((),0.)
    for t,x in r.items():
        if len(t)==1 and t[0] in vi: a[vi[t[0]]]+=x
        elif len(t)==1 and t[0] in wi: i.append(wi[t[0]]); d.append(x)
    return a,i,d,c
A=[[],[],[]]; B=np.zeros((len(lk),N)); b=np.zeros(len(lk))
for r,k in enumerate(lk):
    assert P.cl[k]==P.cu[k] and all(len(t)<=1 for t in rows[k]); a,i,d,c=split(rows[k]); B[r]=a; A[0]+=[r]*len(i); A[1]+=i; A[2]+=d; b[r]=P.cl[k]-c
lu=sla.splu(sp.csc_matrix((A[2],(A[0],A[1])),shape=(len(W),len(W)))); M=lu.solve(-B); m0=lu.solve(b)              # w = M v + m0
def lin(r): a,i,d,c=split(r); d=np.array(d); return a+(d@M[i] if len(i) else 0),c+(d@m0[i] if len(i) else 0.)
r0=rows[0]; assert r0[(ob,)]==-1 and P.cl[0]==-np.inf; Q=np.zeros((N,N)); ku=[next(t[0] for t in rows[k] if len(t)==1 and t[0] in us) for k in bk]; w2=np.array([r0.get((j,j),0.) for j in ku]); w1=np.array([r0.get((j,),0.) for j in ku]); q,c0=lin({t:c for t,c in r0.items() if len(t)<2 and t!=(ob,) and not(t and t[0] in us)}); c0-=P.cu[0]; ii=[];dd=[]
for t,c in r0.items():
    if len(t)==2 and t[0] not in us:
        assert t[0]==t[1]
        if t[0] in vi: Q[vi[t[0]],vi[t[0]]]+=c
        else: ii.append(wi[t[0]]); dd.append(c)
dd=np.array(dd); Mi=M[ii]; mi=m0[ii]; Q+=(Mi.T*dd)@Mi; q=q+2*(dd*mi)@Mi; c0+=float(dd@mi**2)
L=np.zeros((N,N)); c=np.zeros(N)
for i,k in enumerate(bk): r=rows[k]; u=[t[0] for t in r if len(t)==1 and t[0] in us]; assert len(u)==1 and r[(u[0],)]==-1 and r[(V[i],V[i])]==1; L[i],c[i]=lin({t:x for t,x in r.items() if len(t)<2 and t!=(u[0],)}); c[i]-=P.cl[k]        # u_i = v_i^2+L_i v+c_i
h,h0=lin(rows[P.m-1]); h0-=P.cu[P.m-1]; v0=X[V]; uv=lambda v:v**2+L@v+c; f=lambda v:v@Q@v+q@v+c0+w2@uv(v)**2+w1@uv(v); print('reduction %.0fs'%(time.time()-t0),'objective at listed',f(v0),'listed',X[ob],'controls agree %.1e'%abs(v0**2+L@v0+c-X[[next(t[0] for t in rows[k] if len(t)==1 and t[0] in us) for k in bk]]).max(),'h',h@v0+h0,'control weights',w2.min(),w2.max(),w1.min(),w1.max(),'eigs of Q',np.linalg.eigvalsh(Q)[[0,1,-1]],flush=True)
if __name__=='__main__':
    from cvxopt import matrix,solvers; solvers.options.update(show_progress=False,abstol=1e-9,reltol=1e-9,feastol=1e-9,maxiters=60)
    # multipliers: lam (free) for v_i^2+L_i v+c_i-u_i=0, mu>=0 for h'v+h0<=0, a,b>=0 for the control box.
    # g + sum t_i, with [[Q+diag lam,(q+L'lam+mu h)/2],[.,c0+c'lam+mu h0-g]]>=0 and per control  w2 u^2+(w1-lam+a-b)u-a>=t
    n=4*N+2; K=N+1; ix=lambda k,i:k*N+i; G=np.zeros((K*K,n)); C=np.zeros((K,K)); C[:N,:N]=Q; C[:N,N]=C[N,:N]=q/2; C[N,N]=c0          # order: lam,a,b,t,mu,g
    for i in range(N): E=np.zeros((K,K)); E[i,i]=1; E[:N,N]=E[N,:N]=L[i]/2; E[N,N]=c[i]; G[:,i]=-E.ravel()
    E=np.zeros((K,K)); E[:N,N]=E[N,:N]=h/2; E[N,N]=h0; G[:,4*N]=-E.ravel(); G[K*K-1,4*N+1]=1; SC=1e3; blk=[G*SC]; hh=[C.ravel()*SC]
    for i in range(N):
        g=np.zeros((4,n)); g[1:3,ix(0,i)]=.5; g[1:3,ix(1,i)]=-.5; g[1:3,ix(2,i)]=.5; g[3,ix(1,i)]=1; g[3,ix(3,i)]=1; blk.append(g*SC); hh.append(np.array([w2[i],w1[i]/2,w1[i]/2,0])*SC)
    co=np.zeros(n); co[-1]=-1; co[3*N:4*N]=-1; Gl=np.zeros((2*N+1,n)); 
    for r_,j in enumerate(list(range(N,3*N))+[4*N]): Gl[r_,j]=-1
    s=solvers.conelp(matrix(co),matrix(np.vstack([Gl]+blk)),matrix(np.concatenate([np.zeros(2*N+1)]+hh)),{'l':2*N+1,'q':[],'s':[K]+[2]*N}); x=np.array(s['x']).ravel(); lam=x[:N]; mu=max(x[4*N],0.)
    # valid bound recomputed from lam, mu only: exact minimum over v (needs PSD) and over each u in [0,1]
    H=Q+np.diag(lam); g_=q+L.T@lam+mu*h; ev=np.linalg.eigvalsh(H); vs=-np.linalg.lstsq(2*H,g_,rcond=1e-13)[0]; k0=c0+c@lam+mu*h0; bv=k0+g_@vs/2; p=w1-lam; ub=np.where(w2>0,np.clip(-p/(2*np.maximum(w2,1e-300)),0,1),(p<0)*1.); bu=np.minimum(np.minimum(w2*ub**2+p*ub,0),w2+p).sum()
    print('SDP',s['status'],'value',-(co@x),'| recomputed bound',bv+bu,'min eig',ev[0],'stationarity residual %.1e'%abs(2*H@vs+g_).max(),'| UB',X[ob],'rel gap %.2e'%((X[ob]-bv-bu)/X[ob]),'%.0fs'%(time.time()-t0)); np.savez('runs/parab.npz',x=x,lam=lam,mu=mu)
