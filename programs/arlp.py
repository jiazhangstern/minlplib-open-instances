"""Attainable-region dual for reactor networks: convex psi(a,b) on the triangle D of all possible mixtures with grad psi . r + gain <= 0 and psi>=terminal value.  Mixing cannot raise a convex value and for a stirred tank
psi(c)-psi(c-tau r(c)) <= tau grad psi(c).r(c), so the network value is <= the value of the feed.  LP over tensor Chebyshev coefficients with constraint exchange, then a cell-by-cell check (value+gradient+curvature)."""
import sys,time; from show import *; import numpy as np, highspy; from numpy.polynomial import chebyshev as Ch
nm=sys.argv[1]; dg=int(sys.argv[2]); IT=int(sys.argv[3]) if len(sys.argv)>3 else 14; rng=np.random.default_rng(0)
if nm!='ex8_3_13': A1,B1=6.,(3. if nm=='ex8_3_7' else 6.); sg=B1/A1
else: A1=B1=1.; sg=1.
K=[(i,j) for i in range(dg+1) for j in range(dg+1) if i+j<=dg+2]; nK=len(K); Ki=np.array(K); ex=1 if nm!='ex8_3_13' else 0   # extra unknown: theta or lambda
def Phi(a,b,da=0,db=0):
    u=2*a/A1-1; v=2*b/B1-1; I=np.eye(dg+1); D=lambda m,sc:np.array([np.r_[Ch.chebder(I[k],m),np.zeros(dg+1)][:dg+1] for k in range(dg+1)])*(2/sc)**m if m else I
    return ((Ch.chebvander(u,dg)@D(da,A1).T)[:,Ki[:,0]])*((Ch.chebvander(v,dg)@D(db,B1).T)[:,Ki[:,1]])
def tri(n):
    a=rng.random(n); b=rng.random(n); f=a+b>1; a[f]=1-a[f]; b[f]=1-b[f]; k=rng.random(n); a=np.where(k<.15,a*.05,a); b=np.where((k>.15)&(k<.3),b*.03,b); e=(k>.3)&(k<.4); b=np.where(e,1-a,b); l=rng.random(n); a=np.where(l<.12,a*10**(-5*rng.random(n)),a); b=np.where((l>.06)&(l<.18),b*10**(-5*rng.random(n)),b); a=np.where(l>.88,1-10**(-5*rng.random(n)),a); m_=(l>.76)&(l<.88); b=np.where(m_,1-10**(-5*rng.random(n)),b); a=np.where(m_,(1-b)*rng.random(n),a); a=np.maximum(a,1e-9); return np.clip(a,0,1)*A1,np.minimum(np.clip(np.minimum(b,1-a),0,1)*B1,BM)
BM={'ex8_3_7':2.083,'ex8_3_8':4.,'ex8_3_13':1.}[nm]      # no tank or mixture has b above BM: at the tank with the largest b its rate is >=0, so h a^2>=.6b+.1b^2 with a on the mass-balance line
k1f=lambda T:5.4e7*np.exp(-9631.60543532964/T); k2f=lambda T:3.6e5*np.exp(-4815.80271766482/T)
eps=float(sys.argv[4]) if len(sys.argv)>4 else 1e-4; cv=float(sys.argv[6]) if len(sys.argv)>6 else 1e-3
def rowsL(a,b,T=None):          # row.w <= rhs
    if nm=='ex8_3_7': R=-(a*a+.6*a)[:,None]*Phi(a,b,1,0)+(.5*a*a-.6*b-.1*b*b)[:,None]*Phi(a,b,0,1); q=1/(a+b); return np.c_[R,-.6*a]*q[:,None],-eps+0*a
    if nm=='ex8_3_8': R=-(a*a+.6*a)[:,None]*Phi(a,b,1,0)+(a*a-.6*b-.1*b*b)[:,None]*Phi(a,b,0,1); q=1/(a+b); return np.c_[R,0*a]*q[:,None],-.6*b*q-eps
    r1=k1f(800.)*a*b**.3; r2=k2f(800.)*np.sqrt(a)*b**1.8; return -(Phi(a,b,1,0)+Phi(a,b,0,1)),-np.maximum(0,(r1-1)/np.maximum(r1+r2,1e-300))-eps
def rowsT(a,b):                 # row.w >= rhs
    if nm=='ex8_3_7': return np.c_[Phi(a,b),0*a],b+eps
    if nm=='ex8_3_8': return np.c_[Phi(a,b),a-.3],0*a+eps       # psi+lam*(a-.3)>=0
    return Phi(a,b),0*a+eps
def rowsC(a,b,t): R=(np.cos(t)**2)[:,None]*Phi(a,b,2,0)+(2*np.sin(t)*np.cos(t))[:,None]*Phi(a,b,1,1)+(np.sin(t)**2)[:,None]*Phi(a,b,0,2); return (np.c_[R,0*a] if ex else R),0*a+cv
H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',2); H.setOptionValue('primal_feasibility_tolerance',1e-9); inf=highspy.kHighsInf
one=lambda x:np.array([float(x)])
c=np.zeros(nK+ex)
if nm=='ex8_3_7': c[-1]=1.
elif nm=='ex8_3_8': c[:nK]=Phi(one(6),one(0))[0]
else: c[:nK]=50*(Phi(one(1),one(0))+Phi(one(0),one(1)))[0]
for k in range(nK+ex): H.addVar(-100,100); H.changeColCost(k,float(c[k]))
def add(A,lo,up): n,m=A.shape; H.addRows(n,np.broadcast_to(lo,n).astype(float),np.broadcast_to(up,n).astype(float),n*m,np.arange(0,n*m,m,dtype=np.int32),np.tile(np.arange(m,dtype=np.int32),n),A.ravel())
if nm=='ex8_3_7': add(np.c_[Phi(one(6),one(0)),-.6],-inf,0.)
tmp=lambda n:300+500*rng.random(n)**.5 if rng.random()<2 else None
def Lbatch(n):
    a,b=tri(n); return (a,b,None if ex else np.where(rng.random(n)<.35,800.,300+500*rng.random(n)))
q=Lbatch(5000); R,r=rowsL(*q); add(R,-inf,r); a,b=tri(1500); R,r=rowsT(a,b); add(R,r,inf); a,b=tri(4000); R,r=rowsC(a,b,rng.random(4000)*np.pi); add(R,r,inf); t0=time.time(); LB={'ex8_3_7':1.232619191,'ex8_3_8':3.256119092,'ex8_3_13':43.08947815}[nm]
for it in range(IT):
    for sv in ('simplex','ipm','simplex'):
        H.setOptionValue('solver',sv); H.run()
        if H.getModelStatus()==highspy.HighsModelStatus.kOptimal: break
        H.clearSolver()
    else:
        print('LP failed at',it,flush=True); q=Lbatch(3000); R,r=rowsL(*q); add(R,-inf,r); a,b=tri(1500); R,r=rowsC(a,b,rng.random(1500)*np.pi); add(R,r,inf); continue
    sta=H.getModelStatus(); obv=H.getInfo().objective_function_value; w=np.array(H.getSolution().col_value); q=Lbatch(150000); R,r=rowsL(*q); v=R@w-r; k=np.argsort(-v)[:1500]; k=k[v[k]>1e-8]; m1=v.max(); len(k) and add(R[k],-inf,r[k])
    a,b=tri(60000); R,r=rowsT(a,b); v=r-R@w; k=np.argsort(-v)[:300]; k=k[v[k]>1e-8]; m2=v.max(); len(k) and add(R[k],r[k],inf)
    a,b=tri(100000); R,r=rowsC(a,b,rng.random(100000)*np.pi); v=r-R@w; k=np.argsort(-v)[:1000]; k=k[v[k]>1e-8]; m3=v.max(); len(k) and add(R[k],r[k],inf)
    np.savez('runs/%s_psi%s.npz'%(nm,'' if len(sys.argv)<6 else sys.argv[5]),w=w,K=Ki,dg=dg)
    if it%4==3 or it==IT-1: print(it,str(sta)[17:],'LP bound',obv,'listed',LB,'violations rate %.1e terminal %.1e convexity %.1e'%(m1,m2,m3),'%.0fs'%(time.time()-t0),flush=True)
