# recorded: kan_r3_h1_n4
cd . && cat > kanbb.py <<'EOF'
from kan import *; from kancheck import fun
from scipy.optimize import minimize
MARG=1e-9
@nb.njit(cache=True)
def silu(z):
    s=1/(1+np.exp(-z)); d=s*(1-s); return z*s,s+z*d,d*(2+z*(1-2*s))
@nb.njit(cache=True)
def at(T,n,C,w,z):                           # value, slope, curvature (end pieces extended)
    k=0
    while k<n-1 and z>=T[k+1]: k+=1
    d=z-(T[k]+T[k+1])/2; u=C[k]; a,b,c=silu(z); return u[0]+d*(u[1]+d*(u[2]+d*u[3]))+w*a,u[1]+d*(2*u[2]+3*d*u[3])+w*b,2*u[2]+6*d*u[3]+w*c
@nb.njit(cache=True)
def rng1(T,n,C,w,l,h):                       # ranges of value, slope, curvature on [l,h] (end pieces extended), C2 function
    m=(l+h)/2; r=(h-l)/2; v,g,q=at(T,n,C,w,m); a=1e300;b=-1e300
    for k in range(n):
        lo=l if k==0 else max(l,T[k]); hi=h if k==n-1 else min(h,T[k+1])
        if lo>hi: continue
        c=(T[k]+T[k+1])/2; y0=2*C[k,2]+6*C[k,3]*(lo-c); y1=2*C[k,2]+6*C[k,3]*(hi-c); a=min(a,y0,y1); b=max(b,y0,y1)
    _,_,s=silu(m); e=.66*r; s0=max(s-e,-.17);s1=min(s+e,.5); s0=min(s0,s);s1=max(s1,s); a+=min(w*s0,w*s1); b+=max(w*s0,w*s1); Mq=max(abs(a),abs(b)); g0,g1=g-r*Mq,g+r*Mq; Mg=max(abs(g0),abs(g1)); return v-r*Mg,v+r*Mg,g0,g1,a,b,v,g,q
@nb.njit(cache=True)
def im(a,b,c,d): p=(a*c,a*d,b*c,b*d); return min(p),max(p)
@nb.njit(cache=True)
def bound(lo,hi,D0,D1,T,nK,A,wA,b,B,wB,c0,red):
    # returns lower bound, split dim, f(mid) (nan if infeasible); may shrink lo/hi to a face
    p=len(lo);q=len(b)
    for rep in range(2):
        m=(lo+hi)/2;r=(hi-lo)/2; g0=np.zeros((p,q));g1=np.zeros((p,q));gm=np.zeros((p,q));h0=np.zeros((p,q));h1=np.zeros((p,q));hm=np.zeros((p,q)); z0=b.copy();z1=b.copy();zm=b.copy()
        for i in range(p):
            for j in range(q): a=rng1(T[i],nK[i],A[i,j],wA[i,j],lo[i],hi[i]); z0[j]+=a[0];z1[j]+=a[1];g0[i,j],g1[i,j],h0[i,j],h1[i,j],v,gm[i,j],hm[i,j]=a[2],a[3],a[4],a[5],a[6],a[7],a[8]; zm[j]+=v
        nat=c0; inside=True; fm=c0; ok=True; P0=np.zeros(q);P1=np.zeros(q);Pm=np.zeros(q);S0=np.zeros(q);S1=np.zeros(q);Sm=np.zeros(q)
        for j in range(q):
            t0,t1=T[p+j,0],T[p+j,nK[p+j]]; 
            if z0[j]>t1+1e-9 or z1[j]<t0-1e-9: return 1e300,0,np.nan
            if z0[j]<=t0 or z1[j]>=t1: inside=False
            if zm[j]<t0 or zm[j]>t1: ok=False
            a=rng1(T[p+j],nK[p+j],B[j],wB[j],max(z0[j],t0-1e-9),min(z1[j],t1+1e-9)); nat+=a[0]
            a=rng1(T[p+j],nK[p+j],B[j],wB[j],z0[j],z1[j]); P0[j],P1[j],S0[j],S1[j]=a[2],a[3],a[4],a[5]; v,Pm[j],Sm[j]=at(T[p+j],nK[p+j],B[j],wB[j],zm[j]); fm+=v
        G0=np.zeros(p);G1=np.zeros(p);gc=np.zeros(p)
        for i in range(p):
            for j in range(q): u=im(P0[j],P1[j],g0[i,j],g1[i,j]); G0[i]+=u[0];G1[i]+=u[1]; gc[i]+=Pm[j]*gm[i,j]
        ch=False
        if inside and red:
            for i in range(p):
                if r[i]==0: continue
                if G0[i]>1e-7:
                    if lo[i]>D0[i]: return 1e300,0,np.nan
                    hi[i]=lo[i]; ch=True
                elif G1[i]<-1e-7:
                    if hi[i]<D1[i]: return 1e300,0,np.nan
                    lo[i]=hi[i]; ch=True
        if not ch: break
    first=fm; H0=np.zeros((p,p));H1=np.zeros((p,p))
    for i in range(p): first-=r[i]*max(abs(G0[i]),abs(G1[i]))
    for i in range(p):
        for k in range(i+1):
            a=0.;d=0.
            for j in range(q):
                if i==k: x,y=max(0.,max(g0[i,j],-g1[i,j]))**2,max(g0[i,j]**2,g1[i,j]**2)
                else: x,y=im(g0[i,j],g1[i,j],g0[k,j],g1[k,j])
                u=im(S0[j],S1[j],x,y); a+=u[0];d+=u[1]
                if i==k: u=im(P0[j],P1[j],h0[i,j],h1[i,j]); a+=u[0];d+=u[1]
            H0[i,k]=H0[k,i]=a;H1[i,k]=H1[k,i]=d
    # scaled variables t=d/r in [-1,1]
    act=[i for i in range(p) if r[i]>0]; n=len(act); sec=fm
    if n:
        Hc=np.zeros((n,n));g=np.zeros(n);rho=np.zeros(n)
        for x in range(n):
            i=act[x]; g[x]=gc[i]*r[i]
            for y in range(n): k=act[y]; Hc[x,y]=(H0[i,k]+H1[i,k])/2*r[i]*r[k]; rho[x]+=(H1[i,k]-H0[i,k])/2*r[i]*r[k]
        W=Hc.copy()
        for x in range(n): W[x,x]-=rho[x]
        ev,U=np.linalg.eigh(W); y=U.T@g
        if ev[0]>0:
            sec=fm; 
            for x in range(n): sec-=.5*y[x]**2/ev[x]
            # box-limited alternative
            alt=fm
            for x in range(n): 
                t=min(1.,abs(g[x])/max(ev[0],1e-300)); alt+=-abs(g[x])*t+.5*ev[0]*t*t
            sec=max(sec,alt)
        else:
            nn=np.sqrt(n); sec=fm
            # eigen split: |y_x-coordinate| <= ||t||<=sqrt n ; crude and safe
            s1=fm
            for x in range(n): s1-=abs(g[x])
            s1+=.5*ev[0]*n; s2=fm; 
            for x in range(n):
                R=0.
                for k in range(n): R+=abs(U[k,x])
                if ev[x]>0: t=min(R,abs(y[x])/ev[x]); s2+=-abs(y[x])*t+.5*ev[x]*t*t
                else: s2+=-abs(y[x])*R+.5*ev[x]*R*R
            sec=max(s1,s2)
    # split where the uncertainty is largest
    bi=0;bw=-1.
    for i in range(p):
        w=r[i]*(max(abs(G0[i]),abs(G1[i]))-0*abs(gc[i])) if first>-1e200 else r[i]
        w=0.
        for k in range(p): w+=(H1[i,k]-H0[i,k])/2*r[i]*r[k]
        w+=.05*r[i]*(G1[i]-G0[i])
        if w>bw: bw=w;bi=i
    return max(nat,first,sec),bi,(fm if ok else np.nan)
@nb.njit(cache=True,parallel=True)
def batch(L,H,D0,D1,T,nK,A,wA,b,B,wB,c0,red):
    n=len(L); v=np.empty(n);s=np.empty(n,np.int64);f=np.empty(n)
    for i in nb.prange(n): v[i],s[i],f[i]=bound(L[i],H[i],D0,D1,T,nK,A,wA,b,B,wB,c0,red)
    return v,s,f
def main(nm,tl,th,rel):
    P,inp,hid,rep,M,D0,D1,o=build(nm); nb.set_num_threads(th); T,nK=M[0],M[1]; p=len(inp); h,f=fun(M,p); rng=np.random.default_rng(1)
    # soundness test on random boxes (no monotone reduction)
    bad=0;N=20000; ce=rng.uniform(D0,D1,(N,p)); w=10.**rng.uniform(-5,0,N)[:,None]; L=np.maximum(D0,ce-w*rng.random((N,p)));H=np.minimum(D1,ce+w*rng.random((N,p))); v,s,_=batch(L.copy(),H.copy(),D0,D1,*M,False); cnt=0
    for i in range(0,N,4):
        for x in (L[i]+(H[i]-L[i])*rng.random(p),np.where(rng.random(p)<.5,L[i],H[i])):
            z=h(x)
            if all(T[p+j,0]<=z[j]<=T[p+j,nK[p+j]] for j in range(len(z))): cnt+=1; bad+=v[i]>f(x)+1e-8
    print(nm,'soundness violations',bad,'of',cnt,'points',flush=True); assert bad==0
    X=[solx(P,q) for q in readsol(nm).values()]; x0=min(X,key=lambda x:objective(P,x)); feas=lambda x:all(T[p+j,0]<=z<=T[p+j,nK[p+j]] for j,z in enumerate(h(x))) and (x>=D0).all() and (x<=D1).all()
    bx=np.array([x0[z] for z in inp]); bf=f(np.clip(bx,D0,D1)); loc=lambda x:minimize(lambda y:f(y) if feas(y) else 1e6,x,method='Nelder-Mead',options=dict(xatol=1e-11,fatol=1e-13,maxiter=4000)).x; y=loc(np.clip(bx,D0,D1)); 
    if feas(y) and f(y)<bf: bx,bf=y,f(y)
    tol=max(rel*abs(bf),1e-9); g=2; L=np.stack(np.meshgrid(*[np.linspace(D0[i],D1[i],g+1)[:-1] for i in range(p)],indexing='ij'),-1).reshape(-1,p); H=L+(D1-D0)/g; H=np.where(abs(H-D1)<1e-12,D1,H); t0=time.time(); tot=0; it=0; wl=np.inf; last=time.time()
    st=[(L,H)]; print('  listed',objective(P,x0),'start',bf,flush=True)
    while st:
        L,H=st.pop(); 
        if len(L)>40000: st.append((L[40000:],H[40000:])); L,H=L[:40000].copy(),H[:40000].copy()
        else: L,H=L.copy(),H.copy()
        v,s,fm=batch(L,H,D0,D1,*M,True); tot+=len(L); it+=1; k=np.nanargmin(np.where(np.isnan(fm),1e300,fm))
        if fm[k]<bf:
            y=(L[k]+H[k])/2; z=loc(y); y=z if feas(z) and f(z)<f(y) else y
            if feas(y) and f(y)<bf-1e-13: bx,bf=y,f(y); tol=max(rel*abs(bf),1e-9); print('   new best',bf,bx,flush=True)
        keep=v-MARG<bf-tol; dn=v[~keep]; dn=dn[dn<1e299]; wl=min(wl,dn.min()) if len(dn) else wl; L,H,s=L[keep],H[keep],s[keep]
        if len(L):
            i=np.arange(len(L)); mid=(L[i,s]+H[i,s])/2; assert (mid>L[i,s]).all(),'cannot split'; H1=H.copy();H1[i,s]=mid;L2=L.copy();L2[i,s]=mid; st.append((np.concatenate([L,L2]),np.concatenate([H1,H])))
        if time.time()-last>20: last=time.time(); print('   it',it,'boxes',tot,'open',sum(len(a) for a,_ in st),'%.0fs'%(time.time()-t0),flush=True)
        if time.time()-t0>tl: print('   time limit, open',sum(len(a) for a,_ in st)); return
    lb=min(wl-MARG,bf); x=np.zeros(P.n); sv=lambda r:float(r[0])+sum((lambda k,d:float(sum(r[1][z][0][k][e]*d**e for e in range(4))))(*(lambda zz:(min(max(int(np.searchsorted([float(a) for a,_,_ in PC[z]],zz,side='right'))-1,0),len(PC[z])-1),Fr(zz)))(V[z]))+float(r[1][z][1])*V[z]/(1+np.exp(-V[z])) for z in r[1])
    PC={z:None for z in inp+hid}; _,_,_,_,pcs,_,_,_=extract(nm); PC={z:pcs[z] for z in inp+hid}; V={z:float(bx[i]) for i,z in enumerate(inp)}; hv=h(bx); V.update({z:float(hv[j]) for j,z in enumerate(hid)}); defs=set(rep)
    for j in range(P.n): x[j]=sv(rep[j]) if j in rep and j not in V else V.get(j,0.)
    print('  DONE boxes',tot,'bound',lb,'best',bf,'model value',objective(P,x),'viol %.1e'%violation(P,x),'%.0fs'%(time.time()-t0)); better=objective(P,x)<objective(P,x0)-1e-9 and violation(P,x)<1e-8
    r=rec(nm,lb,'numeric-cert','spline network reduced to its %d inputs; second-order interval branch and bound (%d boxes, double precision with margin)'%(p,tot),x=list(x) if better else list(x0)); print('  ',{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')},flush=True)
if __name__=='__main__': [main(n,float(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3])) for n in sys.argv[4:]]
EOF
perl -e 'alarm 116; exec @ARGV' .venv/bin/python kanbb.py 70 4 7e-5 kan_r3_h1_n4 2>&1 | cut -c1-330; cat runs/srdp35.log
