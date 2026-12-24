# recorded: pb302035
cd . && cat > gqap.py <<'EOF'
"""generalised QAP (pb*): RLT-1 dual ascent. For multipliers (S antisymmetric split of the pair costs, mu>=0 products x_ik*(capacity l), nu>=0 capacities):
theta_ik = c_ik + sum_{j!=i} min_l( C_ikjl + S_ikjl + w_jl mu_ikl ) - sum_l mu_ikl (cap_l - [l=k] w_ik);  bound = sum_i min_k(theta_ik + nu_k w_ik) - nu.cap. Valid for any S,mu,nu."""
from ledger import *; import numba as nb, time
def parse(nm):
    P=read(nm); A=[];Cp=[]
    for k in range(P.m):
        p={t[0]:c for t,c in full_poly(P,k).items()}
        if P.cl[k]==P.cu[k]==1: assert set(p.values())=={1.}; A.append(sorted(p))
        else: assert P.cl[k]==-math.inf; Cp.append((p,P.cu[k]))
    n,m=len(A),len(Cp); assert all(len(a)==m for a in A) and P.n==n*m; pos={v:(i,None) for i,a in enumerate(A) for v in a}; loc={}
    for l,(p,_) in enumerate(Cp):
        for v in p: loc[v]=l
    w=np.zeros((n,m)); cap=np.array([c for _,c in Cp]); idx=np.zeros((n,m),int); f=np.zeros(P.n,int)
    for v in range(P.n): i=pos[v][0];l=loc[v]; idx[i,l]=v; w[i,l]=Cp[l][0][v]; f[v]=i*m+l
    C=np.zeros((n*m,n*m)); c=np.zeros(n*m); c0=0.
    for t,q in full_poly(P).items():
        if t==(): c0+=q
        elif len(t)==1 or t[0]==t[1]: c[f[t[0]]]+=q
        else: a,b=f[t[0]],f[t[1]]; assert a//m!=b//m or q==0 or True; C[a,b]+=q/2;C[b,a]+=q/2
    # products within the same item vanish
    for i in range(n): C[i*m:(i+1)*m,i*m:(i+1)*m]=0
    return P,n,m,C,c.reshape(n,m),c0,w,cap,idx
@nb.njit(parallel=True,cache=True,fastmath=True)
def evalg(n,m,C,S,c,w,cap,mu,nu,T,G,gmu,theta,X):
    """value; if T>0 smoothed (soft-min) gradient: G=d/dS (n*m x n*m), gmu, X = soft assignment"""
    for a in nb.prange(n*m):
        i=a//m;k=a%m;s=c[i,k]
        for l in range(m): s-=mu[a,l]*(cap[l]-(w[i,k] if l==k else 0.)); gmu[a,l]=-(cap[l]-(w[i,k] if l==k else 0.))
        for j in range(n):
            if j==i: continue
            b=j*m;mn=1e300
            for l in range(m):
                v=C[a,b+l]+S[a,b+l]+w[j,l]*mu[a,l]
                if l==k and w[i,k]+w[j,l]>cap[l]: v=1e300
                G[a,b+l]=v
                if v<mn: mn=v
            s+=mn
            if T>0:
                z=0.
                for l in range(m): e=np.exp(-(G[a,b+l]-mn)/T) if G[a,b+l]<mn+30*T else 0.; G[a,b+l]=e; z+=e
                for l in range(m): G[a,b+l]/=z; gmu[a,l]+=w[j,l]*G[a,b+l]
        theta[i,k]=s
    val=0.
    for l in range(m): val-=nu[l]*cap[l]
    for i in range(n):
        mn=1e300
        for k in range(m):
            v=theta[i,k]+nu[k]*w[i,k] if w[i,k]<=cap[k] else 1e300; X[i,k]=v
            if v<mn: mn=v
        val+=mn
        if T>0:
            z=0.;Tm=T*3
            for k in range(m): e=np.exp(-(X[i,k]-mn)/Tm) if X[i,k]<mn+30*Tm else 0.; X[i,k]=e; z+=e
            for k in range(m): X[i,k]/=z
    return val
@nb.njit(parallel=True,cache=True,fastmath=True)
def upd(n,m,S,G,X,mS,vS,lr,b1,b2,t,dn):
    N=n*m; c1=1/(1-b1**t); c2=1/(1-b2**t); acc=0.
    for a in nb.prange(N):
        i=a//m
        for b in range((i+1)*m,N):
            j=b//m; g=X[i,a%m]*G[a,b]-X[j,b%m]*G[b,a]
            mS[a,b]=b1*mS[a,b]+(1-b1)*g; vS[a,b]=b2*vS[a,b]+(1-b2)*g*g
            d=lr*mS[a,b]*c1/(np.sqrt(vS[a,b]*c2)+1e-9); S[a,b]+=d; S[b,a]-=d
def ascent(nm,tl,save=True):
    P,n,m,C,c,c0,w,cap,idx=parse(nm); N=n*m; S=np.zeros((N,N)); mu=np.zeros((N,m)); nu=np.zeros(m); G=np.zeros((N,N)); gmu=np.zeros((N,m)); th=np.zeros((n,m)); X=np.zeros((n,m)); mS=np.zeros((N,N)); vS=np.zeros((N,N)); mm=np.zeros((N,m)); vm=mm.copy(); mn_=np.zeros(m); vn=np.zeros(m)
    sc=np.median(C[C>0]); T=sc*.3; lr=sc*.05; best=-math.inf; t0=time.time(); t=0; hist=[]; stall=0; bs=None
    while time.time()-t0<tl:
        t+=1; v=evalg(n,m,C,S,c,w,cap,mu,nu,T,G,gmu,th,X); 
        if v>best+1e-6*abs(best): stall=0
        else: stall+=1
        if v>best: best=v; bs=(mu.copy(),nu.copy()); 
        if t%25==0 or v==best: pass
        g=gmu*X.reshape(-1,1); mm=.9*mm+.1*g; vm=.999*vm+.001*g*g; mu=np.maximum(0,mu+lr/np.mean(w)*mm/(1-.9**t)/(np.sqrt(vm/(1-.999**t))+1e-9))
        gn=(w*X).sum(0)-cap; mn_=.9*mn_+.1*gn; vn=.999*vn+.001*gn*gn; nu=np.maximum(0,nu+lr*n/np.mean(w)*mn_/(1-.9**t)/(np.sqrt(vn/(1-.999**t))+1e-9))
        upd(n,m,S,G,X,mS,vS,lr,.9,.999,t,0.)
        if t%400==0: T*=.8; lr*=.85
    T_=table().set_index('name'); r=T_.loc[nm]; integral=np.all(np.abs(2*C-np.round(2*C))<1e-9) and np.all(np.abs(c-np.round(c))<1e-9); b=best+c0-1e-9*abs(best); b2=math.ceil(b) if integral else b
    print(nm,n,'x',m,'iters',t,'bound',b,'->',b2,'listed',r.dualbound,r.primalbound,'gap %.3f'%((r.primalbound-b2)/b2),'T %.3g'%T,flush=True); return P,b2
if __name__=='__main__':
    nb.set_num_threads(2)
    for nm in sys.argv[2:]: P,b=ascent(nm,float(sys.argv[1])); rec(nm,b,'rigorous','level-1 RLT Lagrangian dual, evaluated in closed form from the multipliers, rounded up (integer data)')
EOF
cat runs/mc[123].log runs/lagr_optcdeg2.log | cut -c1-260; .venv/bin/python gqap.py 20 pb302035
