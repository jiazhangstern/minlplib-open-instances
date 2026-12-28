"""python redchk.py 7|8 seconds seed : feasible points of the original model (random networks, no objective); the reduction used by the certificate is checked on each: feed, limits on tank flow and volume, ranges of the outlet values, rates, and the identity between the objective and the tank sums"""
import sys,time; from nl import *; import casadi as ca, collections
nm='ex8_3_'+sys.argv[1]; TL=float(sys.argv[2]); rng=np.random.default_rng(int(sys.argv[3])); P=read(nm); z=ca.SX.sym('z',P.n)
def E(e):
    o=e[0]
    if o=='n': return float(e[1])
    if o=='v': return z[e[1]]
    a=[E(b) for b in e[1:]]
    if o=='+': return sum(a)
    return {'-':lambda:a[0]-a[1],'*':lambda:a[0]*a[1],'/':lambda:a[0]/a[1],'neg':lambda:-a[0],'^':lambda:a[0]**a[1]}[o]()
g=[(E(P.con[k]) if P.con[k] else 0)+sum(c*z[j] for j,c in P.J[k].items() if c) for k in range(P.m)]; f=(E(P.obj) if P.obj else 0)+sum(c*z[j] for j,c in P.g.items() if c)
S=ca.nlpsol('S','ipopt',dict(x=z,f=0*z[0],g=ca.vertcat(*g)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.max_iter':800,'ipopt.tol':1e-9,'ipopt.bound_relax_factor':0,'ipopt.max_cpu_time':6.})
q=0 if nm[-1]=='8' else 2; V0,F0,Y,T,PR=96,121,(35 if q==0 else 37),(60 if q==0 else 62),(85 if q==0 else 87); t0=time.time(); res=collections.Counter(); best=0; n=ok=0
BAD=[]
while time.time()-t0<TL:
    # consistent start: random flows, volumes, simulated by fixed point of the balances
    g_=np.exp(rng.normal(size=5)*rng.choice([0,2,5])); g_/=g_.sum(); W=np.exp(rng.normal(size=(5,6))*rng.choice([1,3])); W[:,5]+=.3; W/=W.sum(1,keepdims=True); f0=100*g_; F=np.linalg.solve(np.eye(5)-W[:,:5].T,f0); V=np.exp(rng.normal(size=5)*1.5+1.5); x=np.array([.1]*P.n); x[F0:F0+5]=f0; fl=W[:,:5]*F[:,None]
    a=np.full(5,3.); b=np.full(5,1.)
    x[q:q+5]=F; 
    for i in range(5): x[T+5*i:T+5*i+5]=fl[i]
    x[PR:PR+5]=W[:,5]*F; x[PR+5]=100; x[V0:V0+5]=V; x[Y:Y+25]=np.tile([3,1.5,.5,.5,.1],5); r=S(x0=np.minimum(np.maximum(x,P.lb),P.ub),lbx=P.lb,ubx=P.ub,lbg=P.cl,ubg=P.cu); y=np.minimum(np.maximum(np.array(r['x']).ravel(),P.lb),P.ub); n+=1
    if violation(P,y)<1e-7:
        ok+=1; F=y[q:q+5]; V=y[V0:V0+5]; C=y[Y:Y+25].reshape(5,5); a,b=C[:,0],C[:,1]; fl=y[T:T+25].reshape(5,5); pr=y[PR:PR+5]; f0=y[F0:F0+5]; G=.5 if q else 1.
        r1=-(a*a+.6*a); r2=G*a*a-.6*b-.1*b*b; W_=[]
        for M_ in (fl,fl.T):      # orientation of the recycle flows is read from the balances
            W_.append(max(abs(f0*6+M_.T@a-F*a+V*r1).max(),abs(M_.T@b-F*b+V*r2).max(),abs(f0+M_.sum(0)-F).max(),abs(M_.sum(1)+pr-F).max()))
        e_bal=min(W_); bm=np.array([min((6-x)/2,2.0834) if q else min(6-x,4.) for x in a]); out=pr@C/100
        if q: e_obj=max(abs(y[0]/y[1]+objective(P,y)),abs(y[0]-out[1]),abs(y[1]-(.6+.6*(a@V)/100)))
        else: e_obj=max(abs(objective(P,y)+.6*(b@V)/100),abs(out[0]-.3))
        M_=(fl,fl.T)[int(np.argmin(W_))]; D=np.maximum(F,1e-12); reach=np.linalg.solve(np.eye(5)-.999999*(M_/D[:,None]).T,f0)*0
        # share of the tank's content that comes from the feed: s_k F_k = f0_k + sum s_i M_ik
        A_=np.diag(F+1e-9)-M_.T; sh=np.linalg.solve(A_,f0); badk=[k for k in range(5) if a[k]>6+1e-6 or b[k]>bm[k]+1e-6]
        for k in badk: BAD.append((sh[k],F[k],V[k],f0[k],a[k],b[k],M_[k].sum()-M_[k,k],pr[k],bm[k]))
        res[ok]=(e_bal,abs(f0.sum()-100),e_obj,(b-bm).max(),F.max(),V.max(),a.max())
R=np.array(list(res.values())); print(nm,'solves',n,'feasible points',ok); print('largest: balance error %.1e, feed error %.1e, objective identity error %.1e, b minus its limit %.1e, tank flow %.1f (limit 1000), volume %.1f (limit 10000), a %.4f (limit 6)'%tuple(R.max(0)))

print('tanks outside the ranges',len(BAD)); np.set_printoptions(linewidth=170,suppress=True,precision=6)
if BAD: Z=np.array(BAD); print('columns: feed share, flow, volume, own feed, a, b, flow to other tanks, product, b limit'); print(Z[np.argsort(-Z[:,1])][:14]); print('largest volume among them %.2e'%Z[:,2].max(),'largest own feed %.1e'%Z[:,3].max(),'largest flow to others or product %.1e'%Z[:,6:8].max())
