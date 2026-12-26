"""tb.py: lower bound for the 0/1 topology problems on the Q4 mesh with a quadratic form on 2x2 patches.
 compliance = sum_e f_e K^+ f_e  (f_e: 5 stress amplitudes of a solid element, 0 in an empty one, G f = F)
 Q(f) = sum_P f_P M f_P over the patches (= nodes) with Q(d) <= 0 for every d with G d = 0. Then for a reference field f* with G f* = F:
   compliance = sum_P [f_P (K^+/4 + M) f_P] - Q(f) >= sum_P [f_P H f_P - 2 f*_P M f_P] + Q(f*)
 and with multipliers v (equilibrium), lam (volume), mu, eta (four copies of every element in its patches, sums 0):
   compliance >= Q(f*) + 2 v.F - lam V + sum_P min over allowed patterns p of [sum_{e in p} (lam/4 + eta_Pe) - g_p H_p^-1 g_p],  g_Pe = (M f*_P)_e + G_e^T v/4 + mu_Pe """
import numpy as np, itertools
from scipy import sparse; from scipy.sparse.linalg import splu
X4=np.array([(0,0),(1,0),(0,1),(1,1)]); nx,ny=60,40; E=nx*ny
def basis():
    v=[]
    for ex,ey,ga in ((1,1,0),(1,-1,0),(0,0,1)):
        u=np.array([[ex*(x-.5)+ga/2*(y-.5),ey*(y-.5)+ga/2*(x-.5)] for x,y in X4]).ravel(); v.append(u/np.linalg.norm(u))
    for dd in (0,1): h=np.zeros((4,2)); h[:,dd]=[1,-1,-1,1]; v.append(h.ravel()/2)
    return np.array(v).T
Bm=basis()
def sym8(M):      # average over the 8 symmetries of the square (acts on element positions and on nodal force vectors)
    out=np.zeros((20,20)); n=0
    for fl in (0,1):
        for rot in range(4):
            R=np.linalg.matrix_power(np.array([[0,-1],[1,0]]),rot)@(np.diag([-1,1]) if fl else np.eye(2,dtype=int)); g=lambda p:tuple((R@(np.array(p)*2-1)+1)//2)   # corners -> corners
            pe=[[tuple(x) for x in X4].index(g(x)) for x in X4]; S=np.zeros((8,8))
            for a in range(4): S[2*pe[a]:2*pe[a]+2,2*a:2*a+2]=R
            s=Bm.T@S@Bm; T=np.zeros((20,20))
            for a in range(4): T[5*pe[a]:5*pe[a]+5,5*a:5*a+5]=s
            assert abs(T@T.T-np.eye(20)).max()<1e-12; out+=T.T@M@T; n+=1
    return out/n
class Prob:
    def __init__(o,nm,M,mirror):
        z=np.load(nm+'.npz'); fix=set(map(tuple,z['fix'])); o.K0=z['K0']; o.V=float(z['vol']); ke=np.diag(Bm.T@o.K0@Bm); assert abs(Bm.T@o.K0@Bm-np.diag(ke)).max()<1e-9; o.Kp=1/ke; o.idx={}; o.mirror=mirror
        for r in range(ny+1):
            for c in range(nx+1):
                for q in (0,1):
                    if (r,c,q) not in fix: o.idx[r,c,q]=len(o.idx)
        o.n=len(o.idx); o.F=np.zeros(o.n)
        for r,c,q,v in z['load']: o.F[o.idx[int(r),int(c),int(q)]]=v
        I=[];J=[];Vv=[]
        for e in range(E):
            r,c=divmod(e,nx)
            for a,(x,y) in enumerate(X4):
                for q in (0,1):
                    i=o.idx.get((r+y,c+x,q))
                    if i is not None:
                        for k in range(5): I.append(i); J.append(5*e+k); Vv.append(Bm[2*a+q,k])
        o.G=sparse.csr_matrix((Vv,(I,J)),shape=(o.n,5*E)); o.GG=splu((o.G@o.G.T).tocsc())
        # patches: one per node; elements outside the mesh: index E (always empty)
        pe=[]; 
        for r in range(ny+1):
            for c in range(nx+1):
                pe.append([ (r-1+y)*nx+c-1+x if 0<=r-1+y<ny and 0<=c-1+x<nx else E for x,y in X4])
        o.pe=np.array(pe); o.left=np.array([c==0 for r in range(ny+1) for c in range(nx+1)]) if mirror else np.zeros(len(pe),bool)
        al=[p for r in range(5) for p in itertools.combinations(range(4),r) if p not in ((0,3),(1,2))]; H=np.diag(np.tile(o.Kp,4))/4+M; o.M=M; o.cls=[]
        # class A: ordinary patches, class B: patches on the mirror line (the left two elements are images of the right two; weight 1/2)
        A=np.nonzero(~o.left)[0]; o.cls.append((o.pe[A],M,H,al))
        if mirror:
            T=np.zeros((20,20)); m=np.diag([1.,1,-1,1,-1]); 
            for a,b in ((0,1),(2,3)): T[5*a:5*a+5,5*b:5*b+5]=m; T[5*b:5*b+5,5*b:5*b+5]=np.eye(5)
            o.cls.append((o.pe[np.nonzero(o.left)[0]],T.T@M@T/2,T.T@H@T/2,[(),(1,),(3,),(1,3)]))
        o.D=[]
        for pe,Mc,Hc,pats in o.cls:
            L=[]
            for p in pats:
                S=[5*e+i for e in p for i in range(5)]; Hi=np.zeros((20,20)); 
                if S: w=np.linalg.eigvalsh(Hc[np.ix_(S,S)]); assert w[0]>1e-6,w[0]; Hi[np.ix_(S,S)]=np.linalg.inv(Hc[np.ix_(S,S)])
                ind=np.zeros(4); ind[list(p)]=1; bad=(pe==E)@ind>0; L.append((ind,Hi,bad))
            o.D.append((pe,Mc,L))
        o.off=np.cumsum([0]+[len(d[0]) for d in o.D]); o.np=o.off[-1]
        # copies of every element: position in (patch, slot)
        o.slot=np.full((E,4),-1); k=0
        for ci,(pe,Mc,L) in enumerate(o.D):
            for a in range(4):
                for i in np.nonzero(pe[:,a]<E)[0]:
                    if o.left.any() and ci==1 and a in (0,2): continue
                    e=pe[i,a]; j=(o.slot[e]<0).argmax(); o.slot[e,j]=4*(o.off[ci]+i)+a
        assert (o.slot>=0).all(); o.active=np.zeros(4*o.np,bool); o.active[o.slot.ravel()]=True
    def proj(o,z): return z-o.G.T@o.GG.solve(o.G@z-o.F)         # nearest field with G z = F
    def proj0(o,z): return z-o.G.T@o.GG.solve(o.G@z)
    def cen(o,m): # copies with sum zero: subtract the mean over the four copies
        r=np.zeros_like(m); q=m[o.slot]; r[o.slot]=q-q.mean(1,keepdims=True); return r
    def bound(o,v,lam,mu,eta,fs,T=0.):
        """mu: (4 np, 5), eta: (4 np,), fs: 5E with G fs = F.   Returns value and gradients (softmin with temperature T; T=0: exact bound)"""
        fe=np.vstack([fs.reshape(E,5),np.zeros((1,5))]); Gv=np.vstack([(o.G.T@v).reshape(E,5)/4,np.zeros((1,5))]); val=2*v@o.F-lam*o.V; gl=-o.V; gf=np.zeros((E+1,5)); gGv=np.zeros((E+1,5)); gmu=np.zeros((4*o.np,5)); geta=np.zeros(4*o.np); X=np.zeros(E+1)
        for ci,(pe,Mc,L) in enumerate(o.D):
            a0,a1=4*o.off[ci],4*o.off[ci+1]; fp=fe[pe].reshape(-1,20); act=o.active[a0:a1].reshape(-1,4)
            if ci==1: fp=fp*np.repeat(np.array([0,1,0,1]),5)
            Mf=fp@Mc; val+=(Mf*fp).sum(); g=Mf+(Gv[pe]*act[:,:,None]).reshape(-1,20)+mu[a0:a1].reshape(-1,20); et=eta[a0:a1].reshape(-1,4); C=np.empty((len(L),len(pe))); Hg=[]
            for k,(ind,Hi,bad) in enumerate(L): h=g@Hi; Hg.append(h); C[k]=lam/4*ind.sum()+et@ind-(h*g).sum(1); C[k,bad]=1e30
            mn=C.min(0)
            if T>0: w=np.exp(-(C-mn)/T); s=w.sum(0); val+=(mn-T*np.log(s)).sum(); w/=s
            else: val+=mn.sum(); w=(C==mn).astype(float); w/=w.sum(0)
            fh=np.zeros_like(g); gi=np.zeros((len(pe),4))
            for k,(ind,Hi,bad) in enumerate(L): fh+=w[k][:,None]*Hg[k]; gi+=w[k][:,None]*ind
            gl+=gi.sum()/4; geta[a0:a1]=gi.ravel(); gmu[a0:a1]=-2*fh.reshape(-1,5); np.add.at(gGv,pe,(-2*fh.reshape(-1,4,5)*act[:,:,None])); q=2*Mf-2*fh@Mc; np.add.at(gf,pe,q.reshape(-1,4,5)*act[:,:,None])
            np.add.at(X,pe,gi*act/4)
        gv=2*o.F+o.G@(gGv[:E].ravel()/4); return val,gv,gl,gmu,geta,gf[:E].ravel(),X[:E]
