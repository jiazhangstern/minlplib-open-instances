"""test of the constant B of a three-point certificate as an IDENTITY, not only as an inequality; shares no code with tp3b.py / tp3check.py.
for any N points: (sum of g over all triples)/(N-2) = B + 1/2 sum_{l>=1} a_l sum_{i,j} P_l(x_i.x_j) + 1/(6(N-2)) sum_x sum_k |G_k' sum_y v_k(y seen from x)|^2 ; the last two terms are sums of squares, hence >= 0, which proves (sum of g)/(N-2) >= B.
python tp3id.py CERT.npz POINTS.txt|random SEED"""
import sys,numpy as np; from scipy.special import sph_legendre_p,eval_legendre
z=np.load(sys.argv[1]); N,dL,d3=(int(z[k]) for k in('N','dL','d3')); a=z['a']; G=[z['G%d'%k] for k in range(d3+1)]; rg=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 1)
def Pb(k,c): t=np.arccos(np.clip(c,-1,1)); return np.stack([np.reshape(sph_legendre_p(l,k,t),np.shape(t)) for l in range(k,d3+1)],-1)*np.sqrt(2*np.pi)*(-1)**k
def config(kind):
    X=rg.normal(size=(N,3)); 
    if kind=='cap': X[:,2]=np.abs(X[:,2])*4
    return X/np.linalg.norm(X,axis=1,keepdims=True)
o=Pb(0,np.array([1.]))[0]; c0=((o@G[0])**2).sum(); B=((N*N-N)*a[0]-N*a[1:].sum()-N/(3*(N-2))*c0)/2
def test(X,name):
    M=np.clip(X@X.T,-1,1); np.fill_diagonal(M,1.); off=~np.eye(N,dtype=bool)
    sq2=sum(a[l]*eval_legendre(l,M).sum() for l in range(1,dL+1))/2; low=min(eval_legendre(l,M).sum() for l in range(1,dL+1))
    h=sum(a[l]*eval_legendre(l,M) for l in range(dL+1)); T=0.; tri=0.; E=np.zeros((N,N)); D=np.zeros((N,N))
    phi=np.zeros((N,N))
    for i,x in enumerate(X):      # frame with pole x
        e=np.eye(3)[np.argmin(np.abs(x))]; u=np.cross(x,e); u/=np.linalg.norm(u); v=np.cross(x,u); phi[i]=np.arctan2(X@v,X@u); phi[i,i]=0
    e0=o@G[0]
    for k in range(d3+1):
        V=Pb(k,M)@G[k]            # (x,y,column)
        if k>0: V[np.arange(N),np.arange(N)]=0.
        Z=V*np.exp(1j*k*phi)[...,None]; s=Z.sum(1); T+=(np.abs(s)**2).sum()
        n2=(V**2).sum(-1); E+=n2; Z2=Z.copy(); Z2[np.arange(N),np.arange(N)]=0; s2=Z2.sum(1); tri+=(np.abs(s2)**2).sum()-(np.abs(Z2)**2).sum()      # ordered pairs y!=z, both different from x
        if k==0: D=2*(V@e0)
    # sum over unordered triples of g = (N-2) sum_{pairs} pair part + (ordered sum)/6
    g=((N-2)*((h+(D+E)/(3*(N-2)))[off].sum()/2)+tri/6)/(N-2); r=B+sq2+T/(6*(N-2)); print('%-8s sum g/(N-2) %.9f  B+squares %.9f  difference %.1e  pair squares %.6f triple squares %.6f'%(name,g,r,g-r,sq2,T/(6*(N-2))),flush=True); return abs(g-r)
w=[test(config('u'),'uniform'),test(config('cap'),'cap')]
if len(sys.argv)>2 and sys.argv[2]!='random':
    P=np.loadtxt(sys.argv[2],skiprows=1); P=P/np.linalg.norm(P,axis=1,keepdims=True); w.append(test(P,'best')); q=np.linalg.norm(P[:,None]-P[None],axis=-1)[np.triu_indices(N,1)]; print('energy of the best point %.9f'%(1/q).sum())
print('B %.6f'%B,'IDENTITY OK' if max(w)<1e-6 else 'IDENTITY FAILS')
