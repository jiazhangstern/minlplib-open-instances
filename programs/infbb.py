"""infeas1: global bound.  f = f1(category 1 prices) + f2(category 2 prices); linear rows enter with their multipliers; on each box  f(x) <= f(c) + max grad.(x-c) + max(0,-t)/2 * sum H_ii d_i^2,  t from the guaranteed curvature test (infj4.cert2)."""
import sys,time,heapq,multiprocessing as mp; from infj4 import *; from scipy.optimize import minimize
MU=.19575267789741; k0=skipped[0]; assert P.cu[k0]>1e19 and all(float(c)==1 for c in P.J[k0].values() if c); f=f+MU*(sum(val[j] for j,c in P.J[k0].items() if c)-P.cl[k0]); H,gr=ca.hessian(f,p); F=ca.Function('F',[p],[f,gr,H])   # volume row: f <= f + MU*(sum of volumes - minimum)
S1=[(a,c-MU,*r) for a,c,*r in S1]; S2=[(a,c-MU,*r) for a,c,*r in S2]
Fg=ca.Function('Fg',[p],[f,gr]); AZ=[]; sd=[]
for js,a,b in rows:
    v=np.zeros(64); 
    for j,c in js: v[j]=c
    z_=v@Nb
    if np.abs(z_).max()>1e-12: AZ.append(z_); sd.append((a,b))
AZ=np.array(AZ); g0=Nb.T@np.array(Fg(Nb@Xs)[1]).ravel(); hp=highspy.Highs(); hp.setOptionValue('output_flag',False); [hp.addVar(a,b) for a,b in zip(l,u)]; hp.changeColsCost(nz,np.arange(nz,dtype=np.int32),g0); hp.changeObjectiveSense(highspy.ObjSense.kMaximize)
for v,(a,b) in zip(AZ,sd): k_=np.nonzero(np.abs(v)>1e-14)[0]; hp.addRow(a,b,len(k_),k_.astype(np.int32),v[k_])
hp.run(); y=np.array(hp.getSolution().row_dual); y=np.array([v if (v>0 and b<1e29) or (v<0 and a>-1e29) else 0. for v,(a,b) in zip(y,sd)]); lin=y@AZ; const=sum(v*(b if v>0 else a) for v,(a,b) in zip(y,sd) if v)
def FL(z): q=Fg(Nb@z); return float(q[0])-lin@z+const,Nb.T@np.array(q[1]).ravel()-lin
F0,G0_=FL(Xs)
def box(a):
    cat,lo,hi,tol=a; D=np.array(D1 if cat==1 else D2); S=S1 if cat==1 else S2; z=Xs.copy(); st=np.clip(Xs[D],lo[D],hi[D])
    def fu(x): z[D]=x; v,g=FL(z); return -(v-F0),-g[D]
    r=minimize(fu,st,jac=True,bounds=list(zip(lo[D],hi[D])),method='L-BFGS-B',options=dict(maxiter=300,ftol=1e-15,gtol=1e-9)); c=np.clip(r.x,lo[D],hi[D]); v,g=fu(c); v=-v; g=-g; z[D]=c; up=np.where(g>0,g*(hi[D]-c),g*(lo[D]-c)).sum(); t=cert2(D1 if cat==1 else D2,S,z,lo,hi); h=np.diag(-hess_c(z))[D]; w=np.maximum(np.abs(lo[D]-c),np.abs(hi[D]-c)); bd=v+up+max(0,-t)*.5*(np.abs(h)*w*w).sum()
    # split along the direction whose removal helps most: rows of r1/3+r2/6 weighted by width
    ii=np.ix_(D,D); d=1/np.sqrt(np.abs(h)); LAST=cert2.last; sc=LAST.sum(1); lk=np.array([np.abs(np.where(dlmax_[k]>0,dlmax_[k]*(hi[k]-lo[k]),0)) for k in D]); s_=lk*(.3+sc/sc.max()); k=D[int(np.argmax(s_))]; return bd,v,t,int(k)
def hess_c(z): return Nb.T@np.array(F(Nb@z)[2])@Nb
dlmax_=np.abs(LGz).max(0)
def selfcheck():
    ST[:]=S1+S2; Bx_.lo=l-Xs; Bx_.hi=u-Xs; h=hess(Xs); T_=hess_c(Xs); rng=np.random.default_rng(4); bad=0
    for q_ in range(60): x=l+(u-l)*rng.random(nz) if q_%2 else np.where(rng.random(nz)<.5,l,u); s1=rng.choice([.3,.7,1.]); y_=Xs+s1*(x-Xs); bad+=int((np.abs(hess_c(y_)-h.v-h.g@(y_-Xs))>s1*s1*h.r+1e-6).sum())
    print('augmented Hessian error %.1e'%(np.abs(h.v-T_).max()/np.abs(T_).max()),'enclosure violations',bad,flush=True)
if __name__=='__main__':
    selfcheck()
    TL=float(sys.argv[1]); tol=float(sys.argv[2]); nw=int(sys.argv[3]); print('multiplier rows',int((y!=0).sum()),'F at the listed point',F0,'plain gain left over the box %.2e'%np.where(G0_>0,G0_*(u-Xs),G0_*(l-Xs)).sum(),flush=True); t0=time.time(); res={}
    with mp.Pool(nw) as pool:
        for cat in (2,1):
            q=[(l.copy(),u.copy())]; n=0; worst=0.; small=0
            while q and time.time()-t0<TL:
                cur=q[-nw*2:]; del q[-nw*2:]; out=pool.map(box,[(cat,a,b,tol) for a,b in cur],chunksize=1); n+=len(cur)
                for (a,b),(bd,v,t,k) in zip(cur,out):
                    if bd<=tol: worst=max(worst,bd); continue
                    if v>tol: print('BETTER POINT?',cat,v)
                    m=(a[k]+b[k])/2; a2=a.copy(); a2[k]=m; b1=b.copy(); b1[k]=m; q+= [(a,b1),(a2,b)]
                if n%(nw*20)<nw*2: print('  category',cat,'boxes',n,'open',len(q),'%.0fs'%(time.time()-t0),'last bounds',[round(float(o[0]),2) for o in out[:4]],'tests',[round(float(o[2]),2) for o in out[:4]],flush=True)
            res[cat]=(worst if not q else None); print('category',cat,'boxes',n,'open',len(q),'excess bound',res[cat],'%.0fs'%(time.time()-t0),flush=True)
    if None not in res.values(): print('PROVED profit <=',F0+sum(res.values()),'listed',objective(P,X),'relative gap %.2e'%((F0+sum(res.values())-objective(P,X))/objective(P,X)))
