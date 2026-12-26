"""wall.py M.npy OUT.npz SECONDS [BOUND.npz]: cantilever (clamped left edge).  Form Q = sum over node columns c of w_c * (sum of f_P M f_P) - sum over element columns of beta_c f K^+ f ;
finds w, beta >= 0 with w_c + beta_e <= 1 (adjacent columns) and Q <= 0 on all fields that are in equilibrium at the free nodes, by linear programming with cuts from the worst fields (eigenvectors on the real mesh)"""
from tb import *
import sys,time,pickle,highspy; from scipy.sparse.linalg import eigsh
nm='topopt-cantilever_60x40_50'; M=sym8(np.load(sys.argv[1])); out=sys.argv[2]; tl=float(sys.argv[3]); t0=time.time(); o=Prob(nm,M,False); Kp=o.Kp
Qc=[]
for c in range(nx+1):
    I=[];J=[];V=[]
    for r in range(ny+1):
        pe=o.pe[r*(nx+1)+c]; S=[(a,e) for a,e in enumerate(pe) if e<E]
        for a,e in S:
            for b,g in S: B=M[5*a:5*a+5,5*b:5*b+5]; ii,jj=np.nonzero(abs(B)>1e-14); I+=list(5*e+ii); J+=list(5*g+jj); V+=list(B[ii,jj])
    Qc.append(sparse.csr_matrix((V,(I,J)),shape=(5*E,5*E)))
col=np.repeat(np.arange(E)%nx,5); KD=np.tile(Kp,E); GtG=(o.G.T@o.G).tocsr()
d=pickle.load(open('../w/work/%s.pkl'%nm,'rb')); z=np.load('../w/work/%s_root.npz'%nm); u=np.zeros(o.n); u[d['perm']]=z['u'][:o.n]; th=np.clip(z['b'],1e-3,1); f=np.repeat(th,5)*np.tile(1/Kp,E)*(o.G.T@u); print('root compliance',abs(o.F@u),'residual',abs(o.G@f-np.sign(o.F@u)*o.F).max())
g=np.repeat(np.sqrt(1/th-1),5)*f; g[np.repeat(th<.02,5)]=0; a=np.array([g@(q@g) for q in Qc]); b=np.bincount(col,g*g*KD,minlength=nx); print('possible gain by column',a.sum(),'damping loss',b.sum())
if len(sys.argv)>4: Z=np.load(sys.argv[4]); a,b=Z['a'],Z['b']
h=highspy.Highs(); h.setOptionValue('output_flag',False); inf=1e30; LIM=float(__import__('os').environ.get('LIM','.2'))
for c in range(nx+1): h.addVar(0.,1.); h.changeColCost(c,-float(a[c]))
for c in range(nx): h.addVar(0.,1.); h.changeColCost(nx+1+c,float(b[c]))
for c in range(nx+1):
    for e in (c-1,c):
        if 0<=e<nx: h.addRow(-inf,1.,2,np.array([c,nx+1+e],np.int32),np.ones(2))
# smoothness keeps the cuts few
for c in range(nx): h.addRow(-LIM,LIM,2,np.array([c,c+1],np.int32),np.array([1.,-1.]))
TRW=np.load(__import__('os').environ['PREV']) if 'PREV' in __import__('os').environ else None; TR=float(__import__('os').environ.get('TR','.15'))
if TRW is not None:      # trust region around the weights at which the derivatives were taken
    for c in range(nx+1): h.changeColBounds(c,1. if c>=10 else max(0.,TRW['w'][c]-TR),min(1.,TRW['w'][c]+TR))
    for c in range(nx): h.changeColBounds(nx+1+c,max(0.,TRW['be'][c]-TR),min(1.,TRW['be'][c]+TR))
    print('objective at the old weights',TRW['w']@a-TRW['be']@b)
rho=float(__import__("os").environ.get("RHO","3000")); eps=2e-4; it=0; cuts=0; PG=lambda x:o.proj0(x); good=None
while time.time()-t0<tl:
    h.run(); x=np.array(h.getSolution().col_value); w,be=x[:nx+1],x[nx+1:]; A=-sum(w[c]*Qc[c] for c in range(nx+1) if w[c]>0)+sparse.diags(be[col]*KD)+rho*GtG
    ev,Y=eigsh(A.tocsc(),k=16,sigma=-1.2,ncv=60,which='LM',tol=1e-5); it+=1; nadd=0; wm=0
    for k in range(Y.shape[1]):
        y=PG(Y[:,k]); y/=np.linalg.norm(y); q=np.array([y@(Q@y) for Q in Qc]); s=np.bincount(col,y*y*KD,minlength=nx); v=w@q-be@s; wm=max(wm,v)
        if v>-eps*.5: h.addRow(-inf,-eps,2*nx+1,np.arange(2*nx+1,dtype=np.int32),np.r_[q,-s]); nadd+=1
    cuts+=nadd
    if it%10==1 or not nadd: print('it %d objective %.4f worst %.2e smallest eigenvalue %.2e cuts %d  %.0fs'%(it,w@a-be@b,wm,ev.min(),cuts,time.time()-t0),flush=True)
    if not nadd: good=1; break
np.savez(out,w=w,be=be,ok=bool(good)); print('w',w.round(2)); print('beta',be.round(3))
