"""python price.py half seconds delta : weights for the bound of one half. Quadratic master over known piece points, columns from local solves and from pbb3 (branch and bound: proves the piece minimum down to delta below the best known column, or returns a better point). State in runs/pr<half>.npz"""
import sys; src=open('ark_cg.py').read().split("if __name__")[0]; exec(src); from numba import njit
h=int(sys.argv[1]); TL=float(sys.argv[2]); Hh=H[h]; e=Hh['e'].astype(np.int64); t=Hh['t']; rng=np.random.default_rng(h)
@njit(cache=True)
def loc(w,e,x,it):            # projected gradient with Barzilai-Borwein, then the value
    n=40; m=len(w); g=np.zeros(n); xo=x.copy(); go=np.zeros(n); st=2.; best=1e9; bx=x.copy()
    for k in range(it):
        g[:]=0.; v=0.
        for q in range(m):
            s=np.tanh(.5*(x[e[q,0]]+x[20+e[q,1]])); v+=w[q]*s; d=w[q]*.5*(1-s*s); g[e[q,0]]+=d; g[20+e[q,1]]+=d
        if v<best: best=v; bx[:]=x
        if k:
            a=0.;b=0.
            for i in range(n): dx=x[i]-xo[i]; dg=g[i]-go[i]; a+=dx*dx; b+=dx*dg
            if a<1e-22: break
            st=min(max(a/b,1e-2),1e3) if b>1e-16 else 1e3
        xo[:]=x; go[:]=g
        for i in range(n): lo=0. if i<20 else -1.; x[i]=min(max(x[i]-st*g[i],lo),lo+1)
    return best,bx
@njit(cache=True)
def many(w,e,X,it):
    v=np.zeros(len(X)); Y=X.copy()
    for k in range(len(X)): v[k],Y[k]=loc(w,e,X[k].copy(),it)
    return v,Y
cfun=lambda x:f(x[e[:,0]]+x[20+e[:,1]])
import subprocess,os; dl=float(sys.argv[3]); Q='runs/pr%d.npz'%h; pts=[np.r_[tb[m[0]],tb[m[1]]] for m in Hh['maps']]; best=-9; wb=None
if os.path.exists(Q): z=np.load(Q); pts=list(z['pts']); best=float(z['best']); wb=z['wb']
cols=[cfun(x) for x in pts]; t0=time.time(); it=0; stab=0
def pbb(w,T,tl):
    fn='runs/wp%d.txt'%h; open(fn,'w').write('%d\n'%len(w)+''.join('%d %d %.17g\n'%(i,j,q) for (i,j),q in zip(e,w))); o=subprocess.run(['./pbb3',fn,'%.12f'%T,str(tl),'0','1'],capture_output=True,text=True).stdout.strip().split('\n')
    if 'PROVED' in o[-1]: return 'proved',None
    for k,l in enumerate(o):
        if l.startswith('BELOW'): return 'below',np.array([float(q) for q in o[k+1].split()])
    return o[-1][:40],None
while time.time()-t0<TL:
    M=np.array(cols).T; m=M.shape[1]; st=clarabel.DefaultSettings(); st.verbose=False; st.tol_gap_abs=st.tol_gap_rel=1e-11
    r=clarabel.DefaultSolver(sp.triu(sp.csc_matrix(2*M.T@M+1e-13*np.eye(m)),format='csc'),-2*M.T@t,sp.csc_matrix(np.vstack([np.ones((1,m)),-np.eye(m)])),np.r_[6.,np.zeros(m)],[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(m)],st).solve(); lam=np.maximum(np.array(r.x),0); lam*=6/lam.sum(); y=M@lam; v=((y-t)**2).sum(); w=2*(y-t); base=(w@M).min(); it+=1
    S=[rng.uniform(0,1,(1500,40))-np.r_[np.zeros(20),np.ones(20)],(rng.random((1000,40))<.5)-np.r_[np.zeros(20),np.ones(20)]*1.]+[np.clip(np.array([pts[i] for i in np.argsort(w@M)[:150]])+rng.normal(size=(min(150,m),40))*s,np.r_[np.zeros(20),-np.ones(20)],np.r_[np.ones(20),np.zeros(20)]) for s in (0,.1,.3)]
    a,X=many(w,e,np.vstack(S),400); o=np.argsort(a); add=[]; seen=set()
    for i in o:
        if a[i]>=base-1e-7 or len(add)>=40: break
        if round(a[i],6) not in seen: seen.add(round(a[i],6)); add.append(X[i])
    how='local %.6f'%(a[o[0]]-base)
    if base-a[o[0]]<dl/2:
        T=min(base,a[o[0]])-dl; s,x=pbb(w,T,float(sys.argv[4]) if len(sys.argv)>4 else 200); how+=' bb '+s
        if s=='proved':
            lbv=-(w**2).sum()/4-w@t+6*T
            if lbv>best: best=lbv; wb=w.copy(); np.savetxt('runs/best%d_T.txt'%h,[T],fmt='%.12f'); open('runs/best%d.txt'%h,'w').write(open('runs/wp%d.txt'%h).read())
        elif x is not None: 
            how+=' %.6f'%(w@cfun(x)-base); near=np.clip(x+rng.normal(size=(400,40))*np.repeat([.03,.1,.2,.4],100)[:,None],np.r_[np.zeros(20),-np.ones(20)],np.r_[np.ones(20),np.zeros(20)]); a2,X2=many(w,e,np.vstack([x[None],near]),400); add+=[x]+[X2[i] for i in np.argsort(a2)[:15] if a2[i]<base]
    pts+=add; cols+=[cfun(x) for x in add]
    if len(cols)>1200: keep=np.where((np.r_[lam,np.ones(len(cols)-m)]>1e-7)|(w@np.array(cols).T<base+.01))[0]; cols=[cols[i] for i in keep]; pts=[pts[i] for i in keep]
    np.savez('runs/pr%d_.npz'%h,pts=np.array(pts),best=best,wb=w if wb is None else wb,v=v); os.replace('runs/pr%d_.npz'%h,Q); print(h,it,'mix %.6f'%v,'proved %.6f'%best,'columns',m,'support',(lam>1e-3).sum(),'new',len(add),how,'%.0fs'%(time.time()-t0),flush=True)
    if not add and v-best<6*dl*1.05: print('CONVERGED'); break
