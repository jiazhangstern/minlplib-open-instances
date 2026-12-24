from knp5 import *; from scipy.optimize import minimize
import time
nm=sys.argv[1]; tl=float(sys.argv[2]); P,N,c,tv=structure(nm); rng=np.random.default_rng(int(nm[-2:])); iu=np.triu_indices(N,1); t0=time.time(); best=2.;bx=None; k=0
def en(x,p):
    X=x.reshape(N,5); r=np.linalg.norm(X,axis=1,keepdims=True); U=X/r; G=U@U.T; np.fill_diagonal(G,-2); m=G.max(); E=np.exp(p*(G-m)); s=E.sum()/2; f=m+math.log(s)/p; W=E/(2*s)*1.0; g=2*(W@U); g=(g-(g*U).sum(1,keepdims=True)*U)/r; return f,g.ravel()
while time.time()-t0<tl:
    k+=1; x=rng.normal(size=5*N)
    for p in (5,20,80,320,1500,8000,60000,5e5): x=minimize(en,x,args=(p,),jac=True,method='L-BFGS-B',options=dict(maxiter=400 if p<1000 else 1200,maxcor=20)).x
    U=x.reshape(N,5); U=U/np.linalg.norm(U,axis=1,keepdims=True); m=(U@U.T)[iu].max()
    if m<best-1e-9: best=m;bx=U
x=np.zeros(P.n); x[:5*N]=(2*bx).ravel(); x[tv]=8*(1-best)/(-c)*(1-1e-13)
o,v=objective(P,x),violation(P,x); T_=table().set_index('name'); print(nm,'starts',k,'best',o,'viol %.1e'%v,'listed',T_.primalbound[nm],flush=True); np.save(f'runs/prim_{nm}.npy',x)
