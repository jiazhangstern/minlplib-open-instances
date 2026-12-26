"""tverify.py NAME CERT.npz : independent evaluation of the lower bound for the 0/1 topology problem from CERT (v, lam, mu, eta, fs, M and, for the clamped plate, w and be).
Written apart from the optimiser: patches are treated one by one from the mesh; numpy/scipy only.
 1. mesh data come from mesh.py, which compares every element matrix and row with the model.
 2. A = -Q + rho G^T G - del I is factored (banded Cholesky): Q(d) <= rho |G d|^2 for all fields d.
 3. for every allowed 2x2 pattern the matrix of the patch is positive definite (Cholesky with a margin).
 4. bound = Q(f*) + 2 v.F - lam V + sum over patches of the smallest pattern value (- rho |G f* - F|^2).
 5. comparison with real 0/1 designs: the Lagrangian value lies between the bound and the true compliance."""
import numpy as np,sys,itertools; from scipy import sparse; from scipy.linalg import cholesky_banded; from scipy.sparse.linalg import splu
nm,cf=sys.argv[1],sys.argv[2]; z=np.load(nm+'.npz'); C=np.load(cf); K0=z['K0']; V=float(z['vol']); fix=set(map(tuple,z['fix'])); nx,ny=60,40; E=nx*ny; mir='mbb' in nm
X4=[(0,0),(1,0),(0,1),(1,1)]; ev,U=np.linalg.eigh(K0); assert (abs(ev[:3])<1e-9).all() and ev[3]>1
# stress basis: uniform strains and two hourglass modes, orthonormal, checked to diagonalise K0
B=[]
for ex,ey,ga in ((1,1,0),(1,-1,0),(0,0,1)): u=np.array([[ex*(x-.5)+ga/2*(y-.5),ey*(y-.5)+ga/2*(x-.5)] for x,y in X4]).ravel(); B.append(u/np.linalg.norm(u))
for dd in (0,1): h=np.zeros((4,2)); h[:,dd]=[1,-1,-1,1]; B.append(h.ravel()/2)
B=np.array(B).T; ke=np.diag(B.T@K0@B); assert abs(B@np.diag(ke)@B.T-K0).max()<1e-9; Kp=1/ke
v,lam,mu,eta,fs,M=C['v'],float(C['lam']),C['mu'],C['eta'],C['fs'].reshape(E,5),C['M']; w=C['w'] if 'w' in C else np.ones(nx+1); be=C['be'] if 'be' in C else np.zeros(nx); assert lam>=0 and (be>=0).all()
idx={}
for r in range(ny+1):
    for c in range(nx+1):
        for q in (0,1):
            if (r,c,q) not in fix: idx[r,c,q]=len(idx)
n=len(idx); F=np.zeros(n)
for r,c,q,val in z['load']: F[idx[int(r),int(c),int(q)]]=val
I=[];J=[];Va=[]
for e in range(E):
    r,c=divmod(e,nx)
    for a,(x,y) in enumerate(X4):
        for q in (0,1):
            if (r+y,c+x,q) in idx:
                for k in range(5): I.append(idx[r+y,c+x,q]); J.append(5*e+k); Va.append(B[2*a+q,k])
G=sparse.csr_matrix((Va,(I,J)),shape=(n,5*E))
if mir:
    m=np.diag([1.,1,-1,1,-1]); T=np.zeros((20,20))
    for a,b in ((0,1),(2,3)): T[5*a:5*a+5,5*b:5*b+5]=m; T[5*b:5*b+5,5*b:5*b+5]=np.eye(5)
    # M must be invariant under the reflection x -> -x (the images of the patches carry the reflected form)
    S=np.zeros((20,20)); 
    for a,b in ((0,1),(1,0),(2,3),(3,2)): S[5*a:5*a+5,5*b:5*b+5]=m
    M=(M+S.T@M@S)/2
I=[];J=[];Va=[]; P=[]; KB=np.diag(np.tile(Kp,4))/4
for r in range(ny+1):
    for c in range(nx+1):
        el=[(r-1+y)*nx+c-1+x if 0<=r-1+y<ny and 0<=c-1+x<nx else -1 for x,y in X4]
        if mir and c==0: Mp=T.T@M@T/2; Hp=T.T@(KB+M)@T/2      # half of a symmetric patch, written with the two right elements
        else: D=np.zeros(20); [D.__setitem__(slice(5*a,5*a+5),be[(el[a])%nx]*Kp/4) for a in range(4) if el[a]>=0]; Mp=w[c]*M-np.diag(D); Hp=KB+Mp
        P.append((el,Mp,Hp))
        for a in range(4):
            for b in range(4):
                if el[a]>=0 and el[b]>=0:
                    for i in range(5):
                        for j in range(5): I.append(5*el[a]+i); J.append(5*el[b]+j); Va.append(Mp[5*a+i,5*b+j])
Q=sparse.csr_matrix((Va,(I,J)),shape=(5*E,5*E)); Q=(Q+Q.T)/2
# 2. positivity
ok=False
for rho in (1e3,1e4,1e5):
    A=(-Q+rho*(G.T@G)-1e-6*sparse.eye(5*E)).tocoo(); pe=np.array([5*((e%nx)*ny+e//nx)+k for e in range(E) for k in range(5)]); i,j=pe[A.row],pe[A.col]; bw=(i-j).max(); ab=np.zeros((bw+1,5*E)); s=i>=j; np.add.at(ab,(i[s]-j[s],j[s]),A.data[s])
    try: L=cholesky_banded(ab,lower=True); ok=True; break
    except np.linalg.LinAlgError: pass
assert ok; bnd=lambda k: k*2.3e-16*abs(A).sum(1).max(); print('Q(d) <= rho |G d|^2 proved by Cholesky with rho',rho,'band',bw,'smallest pivot %.2e'%L[0].min()**2,'; margin 1e-6 against rounding (3*band*2^-53*norm) %.1e'%bnd(3*bw/2))
# 3.+4.
pats=[p for k in range(5) for p in itertools.combinations(range(4),k) if p not in ((0,3),(1,2))]; Gv=(G.T@v).reshape(E,5); res=np.linalg.norm(G@fs.ravel()-F); tot=2*v@F-lam*V+fs.ravel()@(Q@fs.ravel())-rho*res**2; sm=np.zeros((E,5)); se=np.zeros(E); mn=1e9; g=[]; cache={}
for k,(el,Mp,Hp) in enumerate(P):
    for a in range(4):
        if el[a]>=0: sm[el[a]]+=mu[k,a]; se[el[a]]+=eta[k,a]
print('sums of the copies',abs(sm).max(),abs(se).max())
sm/=4; se/=4; Gs=[]
for k,(el,Mp,Hp) in enumerate(P):
    fp=np.array([fs[e] if e>=0 else np.zeros(5) for e in el]).ravel(); gp=Mp@fp
    for a in range(4):
        if el[a]>=0: gp[5*a:5*a+5]+=Gv[el[a]]/4+mu[k,a]-sm[el[a]]
    best=1e9
    for p in pats:
        if any(el[a]<0 for a in p): continue
        key=(k%(nx+1) if (mir and k%(nx+1)==0) or 'w' in C else -1,p)
        if key not in cache:
            S=[5*a+i for a in p for i in range(5)]
            if S: H=Hp[np.ix_(S,S)]; l=np.linalg.eigvalsh(H)[0]; mn=min(mn,l); assert l>1e-6; cache[key]=(S,np.linalg.inv(H))
            else: cache[key]=(S,None)
        S,Hi=cache[key]; val=sum(lam/4+eta[k,a]-se[el[a]] for a in p)-(gp[S]@Hi@gp[S] if S else 0.); best=min(best,val)
    tot+=best; Gs.append(gp)
print('smallest eigenvalue of a pattern matrix',mn); print('residual of the reference field',res); print('PROVED: compliance >= %.8f'%(tot-1e-8))
# 5. real designs
def design(b):
    f=np.zeros((E,5)); D=np.repeat(b.astype(float),5)*np.tile(ke,E); act=np.asarray((abs(G)@sparse.diags(D)).sum(1)).ravel()>0
    if F[~act].any(): return None
    KK=(G[act]@sparse.diags(D)@G[act].T).tocsc(); u=np.zeros(n); lu=splu(KK); u[act]=lu.solve(F[act]); 
    if abs(KK@u[act]-F[act]).max()>1e-6: return None
    f=(D*(G.T@u)).reshape(E,5); return F@u,f
def lag(b,f):
    L=2*v@F-lam*V+fs.ravel()@(Q@fs.ravel())
    for k,(el,Mp,Hp) in enumerate(P):
        fp=np.array([f[e] if e>=0 else np.zeros(5) for e in el]).ravel(); L+=fp@Hp@fp-2*fp@Gs[k]+sum((lam/4+eta[k,a]-se[el[a]])*b[el[a]] for a in range(4) if el[a]>=0)
    return L
import glob
for fn in sorted(glob.glob('%s_best_*.npy'%nm))+['full']:
    b=np.ones(E) if fn=='full' else np.load(fn).ravel()[:E]; r=design(b)
    if r is None: print(fn,'not a design'); continue
    print(fn.split('/')[-1],'elements',b.sum(),'compliance %.6f'%r[0],'Lagrangian value %.6f'%lag(b,r[1]),'above the bound:',lag(b,r[1])>=tot-1e-8,'; at most the compliance + lam*(elements - V):',lag(b,r[1])<=r[0]+lam*(b.sum()-V)+1e-7)
