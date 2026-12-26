# appended to tverify's data: own tests of the two key steps
import sys; exec(open('tverify.py').read().split('# 5. real designs')[0]); from scipy.sparse.linalg import eigsh
g=np.random.default_rng(77); A0=(Q-rho*(G.T@G)).tocsc(); print('OWN largest eigenvalue of Q - rho G^T G (Lanczos, must be < 0): %.3e'%eigsh(A0,k=1,sigma=1.0,which="LM",tol=1e-6,return_eigenvectors=False)[0])
# own value of the bound: minimum of the full Lagrangian, patch by patch, with least squares instead of inverses
c0=2*v@F-lam*V+fs.ravel()@(Q@fs.ravel())-rho*res**2; tot2=c0; pick=[]
for k,(el,Mp,Hp) in enumerate(P):
    b=[]
    for bits in range(16):
        p=[a for a in range(4) if bits>>a&1]
        if bits in (9,6) or any(el[a]<0 for a in p): continue
        S=[5*a+i for a in p for i in range(5)]; val=sum(lam/4+eta[k,a]-se[el[a]] for a in p)
        if S: H=Hp[np.ix_(S,S)]; H=(H+H.T)/2; x=np.linalg.solve(H,Gs[k][S]); val+=x@H@x-2*Gs[k][S]@x
        b.append(val)
    tot2+=min(b)
print('OWN bound %.8f'%tot2)
# identity: Lagrangian(b,f) = compliance energy + lam (sum b - V) - [Q(f-f*)] - 2 v.(Gf-F) for arbitrary f with support b
w=0
for t in range(20):
    b=g.integers(0,2,E); f=g.normal(size=(E,5))*b[:,None]; L=c0+rho*res**2
    for k,(el,Mp,Hp) in enumerate(P):
        fp=np.array([f[e] if e>=0 else np.zeros(5) for e in el]).ravel(); L+=fp@Hp@fp-2*fp@Gs[k]+sum((lam/4+eta[k,a]-se[el[a]])*b[el[a]] for a in range(4) if el[a]>=0)
    d=(f-fs).ravel(); T=(f**2*Kp).sum()+lam*(b.sum()-V)+d@(Q@d)-2*v@(G@f.ravel()-F); w=max(w,abs(L-T)/(1+abs(T)))
print('OWN identity, largest relative difference %.2e'%w)
