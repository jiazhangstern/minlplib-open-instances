"""exact re-check of the dual certificates: y taken as exact rationals, cone membership tested exactly, residual and value summed in rational arithmetic;
every matrix/right-hand-side entry is allowed a relative error of 1e-12 (they are computed from the model data in double precision)"""
from nucrec import *; import nuccone; from fractions import Fraction as F
nm,m,kap=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); C=(1.25,1.1,1.,.9,.8,.7,.6,.5,.4,.3,.2,.1); nuccone.fresh=lambda _:m
s=C2(nm,None,C); s.m=m; s.kl=np.full(s.T,kap); s.ku=np.full(s.T,1.2*s.rho*(1+1e-9)); s.build(); st=clarabel.DefaultSettings(); st.verbose=False; st.max_threads=1; q=np.zeros(s.nv); q[-1]=-1.; b=s.b.copy(); b[s.srow]=1.
z=clarabel.DefaultSolver(sparse.csc_matrix((s.nv,s.nv)),q,s.M,b,s.cones,st).solve(); y=np.array(z.z); o=0; Y=[None]*len(y)
for c in s.cones:
    k=c.dim if hasattr(c,'dim') else None; t=type(c).__name__
    if t.startswith('Zero'): 
        for i in range(o,o+k): Y[i]=F(float(y[i]))
        o+=k
    elif t.startswith('Nonneg'):
        for i in range(o,o+k): Y[i]=F(max(float(y[i]),0.))
        o+=k
    else:
        u,v=float(y[o+1]),float(y[o+2]); w=max(float(y[o]),float(np.hypot(u,v))*(1+1e-14)+1e-300); assert F(w)**2>=F(u)**2+F(v)**2; Y[o],Y[o+1],Y[o+2]=F(w),F(u),F(v); o+=3
assert o==len(y); n,T=s.n,s.T
hi=np.concatenate([np.full(n,1.08/s.sd),np.full(n*T,2.),np.full(n*T,1.08*2/s.sd),np.full(len(C)*n*(T-1),max(C)*s.AA/m*2/s.sd),[10.]])*(1+1e-9); lo=np.concatenate([np.zeros(n+2*n*T),np.full(len(C)*n*(T-1),-1e3),[-1.]]); M=s.M.tocsc(); eps=F(1,10**12); tot=F(0)
val=sum((F(float(b[i]))*Y[i] for i in range(len(b)) if b[i]),F(0)); err=sum((abs(F(float(b[i]))*Y[i]) for i in range(len(b)) if b[i]),F(0))*eps
for j in range(s.nv):
    r=F(float(q[j])); a=F(0); H,L=F(float(hi[j])),F(float(lo[j]))
    for t in range(M.indptr[j],M.indptr[j+1]): e=F(float(M.data[t]))*Y[M.indices[t]]; r+=e; a+=abs(e)
    tot+=max(-r*H,-r*L); err+=a*eps*max(abs(H),abs(L))
S=val+tot+err; print(nm,'k_T >= %.6f impossible:'%kap,bool(S<0),'certified slack %.3e (value %.3e, residual %.1e, data allowance %.1e)'%(float(S),float(val),float(tot),float(err)),str(z.status),flush=True)
