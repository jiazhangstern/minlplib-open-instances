# recorded: lukvle10
cd . && pkill -f "lukvle.py 9e-5"; cat > lukvle2.py <<'EOF'
"""lukvle10 with a telescoping potential.  sum c(z_i) = 500 lam + phi(z_0) + sum_{i<499} [c(z_i)-phi(z_i)+phi(z_{i+1})-lam] + [c(z_499)-phi(z_499)-lam],
phi = quadratic on the two squares around the fixed points +-(s,s), s=1/sqrt2, and 0 elsewhere (any phi is valid: the identity is exact).  Box graph, outward rounding, adaptive splitting."""
from lukvle import *; from scipy.linalg import solve_discrete_lyapunov
s_=2**-.5; lam=0.70710678118654; N=500; R=32.
def model(sg,delta):
    a=b=sg*s_; h=1e-4; gr=lambda f,x:np.array([(f(x+e)-f(x-e))/(2*h) for e in np.eye(2)*h]); f=lambda x:cost(x[0],x[1]); He=lambda f,x:np.array([gr(lambda y:gr(f,y)[i],x) for i in range(2)])
    T=lambda x:(lambda c:np.array([c,((3-2*c)*c+1-x[1])/2]))(((3-2*x[1])*x[1]+1-x[0])/2); z=np.array([a,b]); D=np.array([gr(lambda y:T(y)[i],z) for i in range(2)]); g=gr(f,z); p=np.linalg.solve(np.eye(2)-D.T,g)
    M=He(f,z)+sum(p[i]*He(lambda y:T(y)[i],z) for i in range(2))-delta*np.eye(2); A=np.eye(4)-np.kron(D.T,D.T); H=np.linalg.solve(A,M.flatten()).reshape(2,2); return np.array([a,b,p[0],p[1],H[0,0],(H[0,1]+H[1,0])/2,H[1,1]])
@nb.njit(cache=True)
def mul(a,b): p=(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]); return dnn(min(p)),upp(max(p))
@nb.njit(cache=True)
def add(a,b): return dnn(a[0]+b[0]),upp(a[1]+b[1])
@nb.njit(cache=True)
def sc(k,a): return (dnn(k*a[0]),upp(k*a[1])) if k>=0 else (dnn(k*a[1]),upp(k*a[0]))
@nb.njit(cache=True)
def phi(q,x,y):                              # interval value of the quadratic, x,y intervals
    if q[7]==0: return 0.,0.
    u=(dnn(x[0]-q[0]),upp(x[1]-q[0]));v=(dnn(y[0]-q[1]),upp(y[1]-q[1])); r=add(sc(q[2],u),sc(q[3],v)); r=add(r,sc(q[4]/2,sq(u[0],u[1]))); r=add(r,sc(q[6]/2,sq(v[0],v[1]))); return add(r,sc(q[5],mul(u,v)))
@nb.njit(cache=True)
def dphi(q,x,y):
    if q[7]==0: return (0.,0.),(0.,0.)
    u=(dnn(x[0]-q[0]),upp(x[1]-q[0]));v=(dnn(y[0]-q[1]),upp(y[1]-q[1])); return add((q[2],q[2]),add(sc(q[4],u),sc(q[5],v))),add((q[3],q[3]),add(sc(q[5],u),sc(q[6],v)))
@nb.njit(cache=True)
def pw(l,h,e0,e1):                           # [l,h]^[e0,e1], 0<l<=h
    a,b=np.log(l),np.log(h); p=mul((dnn(a),upp(b)),(e0,e1)); return np.exp(p[0])*(1-1e-14),np.exp(p[1])*(1+1e-14)
@nb.njit(cache=True)
def dc(x,y):                                 # gradient of the pair cost, 0 not in x,y
    A=sq(x[0],x[1]);B=sq(y[0],y[1]); lA=(dnn(np.log(A[0])),upp(np.log(A[1])));lB=(dnn(np.log(B[0])),upp(np.log(B[1])))
    p=add(mul(add(B,(1.,1.)),pw(A[0],A[1],B[0],B[1])),mul(pw(B[0],B[1],dnn(A[0]+1),upp(A[1]+1)),lB)); q=add(mul(add(A,(1.,1.)),pw(B[0],B[1],A[0],A[1])),mul(pw(A[0],A[1],dnn(B[0]+1),upp(B[1]+1)),lA)); return mul(sc(2.,x),p),mul(sc(2.,y),q)
@nb.njit(cache=True)
def weights(b,qa,Q,im,out):                  # out[l]: lower bound of c-phi_a+phi_l(T)-lam ; out[3]: end cost c-phi_a-lam ; out[4]: start phi_a
    x=(b[0],b[1]);y=(b[2],b[3]); c=clow(b[0],b[1],b[2],b[3]); f=phi(qa,x,y); C=(im[0],im[1]);D=(im[2],im[3]); L=(-0.70710678118655,-0.70710678118654)
    for l in range(3): g_=phi(Q[l],C,D); out[l]=dnn(dnn(dnn(c-f[1])+g_[0])+L[0])
    out[3]=dnn(dnn(c-f[1])+L[0]); out[4]=f[0]
    if x[0]<=1e-3<=x[1]+2e-3 or y[0]<=1e-3<=y[1]+2e-3 or max(b[1]-b[0],b[3]-b[2])>.3 or max(abs(b[0]),abs(b[2]))>4: return
    m0,m1=(b[0]+b[1])/2,(b[2]+b[3])/2; r0,r1=upp(max(b[1]-m0,m0-b[0])),upp(max(b[3]-m1,m1-b[2])); X=(m0,m0);Y=(m1,m1); cm=clow(m0,m0,m1,m1); fm=phi(qa,X,Y); im2=image(m0,m0,m1,m1); g0,g1=dc(x,y); h0,h1=dphi(qa,x,y); g0=add(g0,(-h0[1],-h0[0])); g1=add(g1,(-h1[1],-h1[0]))
    s1=sc(.5,(dnn(3-4*b[3]),upp(3-4*b[2]))); s2=sc(.5,(dnn(3-4*C[1]),upp(3-4*C[0])))
    e=dnn(dnn(cm-fm[1])+L[0]); out[3]=max(out[3],dnn(e-upp(upp(r0*max(abs(g0[0]),abs(g0[1])))+upp(r1*max(abs(g1[0]),abs(g1[1])))))); 
    q0=phi(qa,X,Y)[0]; out[4]=max(out[4],dnn(q0-upp(upp(r0*max(abs(h0[0]),abs(h0[1])))+upp(r1*max(abs(h1[0]),abs(h1[1]))))))
    for l in range(3):
        k0,k1=dphi(Q[l],C,D); t0=add(sc(-.5,k0),sc(-.5,mul(s2,k1))); t1=add(mul(s1,k0),mul(add(mul(s1,s2),(-.5,-.5)),k1)); u0=add(g0,t0);u1=add(g1,t1); pm=phi(Q[l],(im2[0],im2[1]),(im2[2],im2[3]))
        out[l]=max(out[l],dnn(dnn(e+pm[0])-upp(upp(r0*max(abs(u0[0]),abs(u0[1])))+upp(r1*max(abs(u1[0]),abs(u1[1]))))))
@nb.njit(cache=True,parallel=True)
def allw(B,ids,lab,Q):
    n=len(ids); W=np.empty((n,5))
    for i in nb.prange(n): b=B[ids[i]]; im=image(b[0],b[1],b[2],b[3]); weights(b,Q[lab[i]],Q,im,W[i])
    return W
@nb.njit(cache=True,parallel=True)
def sweep2(ptr,idx,W,lab,N,thr):
    n=len(W); V=np.full((N,n),1e30); V[0]=W[:,3]
    for m in range(1,N):
        for i in nb.prange(n):
            b=1e30
            for e in range(ptr[i],ptr[i+1]): j=idx[e]; b=min(b,dnn(W[i,lab[j]]+V[m-1,j],2))
            V[m,i]=b
    F=W[:,4].copy(); best=np.full(n,1e30); lb=1e30
    for i in range(n): lb=min(lb,dnn(F[i]+V[N-1,i]))
    for m in range(N):
        for i in nb.prange(n): best[i]=min(best[i],dnn(F[i]+V[N-1-m,i]))
        if m<N-1:
            G=np.full(n,1e30)
            for i in range(n):
                if F[i]+V[N-1-m,i]<thr:
                    for e in range(ptr[i],ptr[i+1]):
                        j=idx[e]; f=dnn(F[i]+W[i,lab[j]],2)
                        if f<G[j]: G[j]=f
            F=G
    return lb,best
def label(b): return 1 if b[0]>=.5 and b[1]<=1 and b[2]>=.5 and b[3]<=1 else 2 if b[0]>=-1 and b[1]<=-.5 and b[2]>=-1 and b[3]<=-.5 else 0
if __name__=='__main__':
    tol,tl,frac,dl=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); nb.set_num_threads(int(sys.argv[5])); Q=np.zeros((3,8)); Q[1,:7]=model(1,dl); Q[2,:7]=model(-1,dl); Q[1:,7]=1; print(Q[1:].round(4).tolist())
    # soundness: random points in random boxes, all labels
    bad=0; out=np.empty(5); T=lambda a,b:(lambda c:(c,((3-2*c)*c+1-b)/2))(((3-2*b)*b+1-a)/2); ph=lambda q,x,y:q[7]*(q[2]*(x-q[0])+q[3]*(y-q[1])+q[4]/2*(x-q[0])**2+q[5]*(x-q[0])*(y-q[1])+q[6]/2*(y-q[1])**2); tight=[]
    for t in range(40000):
        w=10.**rng.uniform(-6,0); a=rng.integers(3); ctr=rng.uniform(-2.5,2.5,2) if a==0 else (1 if a==1 else -1)*rng.uniform(.5,1,2); l=ctr-w*rng.random(2);h=ctr+w*rng.random(2); b=np.array([l[0],h[0],l[1],h[1]]); im=image(*b); weights(b,Q[a],Q,im,out); p=l+(h-l)*rng.random(2); c,d=T(*p); v=cost(*p)-ph(Q[a],*p)-lam
        bad+=any(out[k]>v+ph(Q[k],c,d)+1e-13*(1+abs(v)+abs(ph(Q[k],c,d))) for k in range(3)) or out[3]>v+1e-13*(1+abs(v)) or out[4]>ph(Q[a],*p)+1e-13*(1+abs(ph(Q[a],*p)))
    print('weight soundness violations',bad,'of 40000')
    thr=UB*(1-tol)-N*lam-1e-9; B=[(-R,R,-R,R)]; ch=[-1]; alive=[True]; t0=time.time()
    def split(u): ch[u]=len(B); a0,a1,b0,b1=B[u]; am,bm=(a0+a1)/2,(b0+b1)/2; B.extend([(a0,am,b0,bm),(am,a1,b0,bm),(a0,am,bm,b1),(am,a1,bm,b1)]); ch.extend([-1]*4); alive.extend([True]*4)
    for _ in range(7): [split(u) for u in range(len(B)) if ch[u]<0]
    for it in range(100000):
        leaf=np.full(len(B),-1,np.int64); L=[u for u in range(len(B)) if ch[u]<0 and alive[u]]; leaf[L]=np.arange(len(L)); Bn=np.array(B); ptr,idx,c,ids,k=graph(Bn,np.array(ch),leaf,0,80_000_000)
        if k<0 or len(L)>600_000: print('too large',len(L),k); break
        lab=np.array([label(B[u]) for u in ids]); W=allw(Bn,ids,lab,Q); lb,best=sweep2(ptr,idx,W,lab,N,thr); crit=np.where(best<thr)[0]
        for i in np.where(best>=thr)[0]: alive[ids[i]]=False
        if it%int(sys.argv[6])==0 or not len(crit): print('it',it,'boxes',len(L),'edges',k,'bound %.6f need %.6f'%(lb+N*lam,thr+N*lam),'critical',len(crit),'%.0fs'%(time.time()-t0),flush=True)
        if not len(crit):
            d=UB*(1-tol)-1e-8; r=rec('lukvle10',d,'rigorous','chain = orbit of a planar map; telescoping quadratic potential at the two fixed points + cheapest path in an adaptively refined outward-rounded box graph (500 steps)',x=list(x)); print({k_:r[k_] for k_ in ('listed_dual','new_dual','listed_primal','relgap','closed')}); break
        if time.time()-t0>tl: print('time'); break
        lv=lb+frac*(thr-lb); [split(ids[i]) for i in crit if best[i]<=lv]
EOF
perl -e 'alarm 112; exec @ARGV' .venv/bin/python lukvle2.py 5e-5 70 0.3 0.1 4 4 2>&1 | cut -c1-260 | tail -30
