"""opt2.py NAME START.npz OUT.npz SECONDS M0.npy [WALL.npz]: as opt.py, with the form M (33 parameters) as a variable; its constraints enter as log-det barriers. Exact bound printed with the current M."""
from lb import lbfgs; from tb import *; from msdp import BM,Adm,null,off,Kp as KP,qk,finew
import sys,time; from scipy.optimize import minimize
if __name__=='__main__': nm,start,out,tl=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4])
t0=time.time(); nb=len(BM); EPS=1.5e-4; DL=.004
class P2(Prob):
    def __init__(o,nm,mirror,w=None,be=None):
        super().__init__(nm,np.zeros((20,20)),mirror); o.w,o.be=w,be; ad=Adm(); o.kv=[]
        for k in ad.KV: N=null(np.array(k)); Ph=np.vstack([np.exp(1j*(np.array(k)@z))*np.eye(5) for z in off])@N; o.kv.append((Ph,np.array([-(Ph.conj().T@m@Ph) for m in BM])))
        o.lists=[[p for p in itertools.chain(*[itertools.combinations(range(4),r) for r in range(5)]) if p not in ((0,3),(1,2))],[(),(1,),(3,),(1,3)]]
        T=np.zeros((20,20)); m=np.diag([1.,1,-1,1,-1]); 
        for a,b in ((0,1),(2,3)): T[5*a:5*a+5,5*b:5*b+5]=m; T[5*b:5*b+5,5*b:5*b+5]=np.eye(5)
        o.T=T; K4=np.diag(np.tile(o.Kp,4))/4
        if w is None: o.par=[(o.D[0][0],np.eye(20),1.,np.zeros(20))]+([(o.D[1][0],T,.5,np.zeros(20))] if mirror else [])      # (patches, map, weight, damping)
        else:
            o.par=[]; A=o.D[0][0]
            for c in range(nx+1): b=np.array([0. if not(0<=c-1+x<nx) else be[c-1+x] for x,y in X4]); o.par.append((A[c::nx+1],np.eye(20),w[c],np.repeat(b,5)*np.tile(o.Kp,4)/4))
            order=np.concatenate([np.arange(c,len(A),nx+1) for c in range(nx+1)]); rk=np.argsort(order)      # patches are now sorted by column: renumber the slots
            sl=o.slot//4; a=o.slot%4; o.slot=4*rk[sl]+a; o.active[:]=False; o.active[o.slot.ravel()]=True
        o.K4=K4; o.offs=np.cumsum([0]+[len(p[0]) for p in o.par])
    def setM(o,M):
        o.D=[]; o.mapp=[]
        for ci,(pe,T,wt,da) in enumerate(o.par):
            half=T is not o.par[0][1] and wt==.5 and o.mirror and ci==1; ww=wt
            Mc=ww*(T.T@M@T)-np.diag(da); Hc=(T.T@o.K4@T)*(.5 if half else 1.)+Mc; L=[]
            for p in o.lists[1 if half else 0]:
                S=[5*e+i for e in p for i in range(5)]; Hi=np.zeros((20,20))
                if S:
                    try: np.linalg.cholesky(Hc[np.ix_(S,S)])
                    except np.linalg.LinAlgError: return False
                    Hi[np.ix_(S,S)]=np.linalg.inv(Hc[np.ix_(S,S)])
                ind=np.zeros(4); ind[list(p)]=1; L.append((ind,Hi,(pe==E)@ind>0))
            o.D.append((pe,Mc,L))
        o.off=o.offs; return True
    def boundM(o,v,lam,mu,eta,fs,T=0.):
        o.DC={}
        fe=np.vstack([fs.reshape(E,5),np.zeros((1,5))]); Gv=np.vstack([(o.G.T@v).reshape(E,5)/4,np.zeros((1,5))]); val=2*v@o.F-lam*o.V; gl=-o.V; gf=np.zeros((E+1,5)); gGv=np.zeros((E+1,5)); gmu=np.zeros((4*o.np,5)); geta=np.zeros(4*o.np); DM=np.zeros((20,20)); X=np.zeros(E+1)
        for ci,(pe,Mc,L) in enumerate(o.D):
            a0,a1=4*o.off[ci],4*o.off[ci+1]; act=o.active[a0:a1].reshape(-1,4); a5=np.repeat(act,5,axis=1); fp=fe[pe].reshape(-1,20)*a5; Mf=fp@Mc; val+=(Mf*fp).sum(); g=Mf+(Gv[pe]*act[:,:,None]).reshape(-1,20)+mu[a0:a1].reshape(-1,20); et=eta[a0:a1].reshape(-1,4); C=np.empty((len(L),len(pe))); Hg=[]
            for k,(ind,Hi,bad) in enumerate(L): h=g@Hi; Hg.append(h); C[k]=lam/4*ind.sum()+et@ind-(h*g).sum(1); C[k,bad]=1e30
            mn=C.min(0)
            if T>0: w=np.exp(-(C-mn)/T); s=w.sum(0); val+=(mn-T*np.log(s)).sum(); w/=s
            else: val+=mn.sum(); w=(C==mn).astype(float); w/=w.sum(0)
            fh=np.zeros_like(g); gi=np.zeros((len(pe),4)); Dc=fp.T@fp
            for k,(ind,Hi,bad) in enumerate(L):
                if ind.sum(): wh=w[k][:,None]*Hg[k]; fh+=wh; gi+=w[k][:,None]*ind; Dc+=wh.T@Hg[k]
            q=fh.T@fp; Dc-=q+q.T; Tm,wt=o.par[ci][1],o.par[ci][2]; o.DC[ci]=Dc; DM+=wt*(Tm@Dc@Tm.T)
            gl+=gi.sum()/4; geta[a0:a1]=gi.ravel(); gmu[a0:a1]=-2*fh.reshape(-1,5); np.add.at(gGv,pe,(-2*fh.reshape(-1,4,5)*act[:,:,None])); np.add.at(gf,pe,(2*Mf-2*fh@Mc).reshape(-1,4,5)*act[:,:,None]); np.add.at(X,pe,gi*act/4)
        return val,2*o.F+o.G@(gGv[:E].ravel()/4),gl,gmu,geta,gf[:E].ravel(),DM,X[:E]
    def barrier(o,m):
        M=sum(a*b for a,b in zip(m,BM)); val=0; g=np.zeros(nb)
        for p in ((0,),(0,1),(0,1,2),(0,1,2,3)):
            S=np.ix_(*[[5*e+i for e in p for i in range(5)]]*2); H=(o.K4*(1-DL)+M)[S]
            try: L=np.linalg.cholesky(H)
            except np.linalg.LinAlgError: return None
            val+=2*np.log(np.diag(L)).sum(); Hi=np.linalg.inv(H); g+=[(Hi*b[S]).sum() for b in BM]
        for Ph,c in o.kv:
            H=np.tensordot(m,c,1)-EPS*np.eye(c.shape[1])
            try: L=np.linalg.cholesky(H)
            except np.linalg.LinAlgError: return None
            val+=2*np.log(np.diag(L).real).sum(); Hi=np.linalg.inv(H); g+=np.einsum('ij,kji->k',Hi,c).real
        return val,g
if __name__=='__main__':
    mir='mbb' in nm; W=np.load(sys.argv[6]) if len(sys.argv)>6 and sys.argv[6][:2]!='--' else None; o=P2(nm,mir,None if W is None else W['w'],None if W is None else W['be']); nE=5*E; a=nE+1; b=a+20*o.np; c=b+4*o.np; dz=c+nE
    z=np.load(start); x=z['x']; 
    if len(x)==dz:
        # interior start: mix of the given form and the centre of the admissible set
        M0=sym8(np.load(sys.argv[5])); m0=np.array([(M0*q).sum() for q in BM]); mc=np.array([(sym8(-np.diag(np.tile(o.Kp,4))/8)*q).sum() for q in BM]); 
        for s in (.02,.05,.1,.2,.4):
            m=(1-s)*m0+s*mc
            if o.barrier(m) is not None: print('mixed',s); break
        x=np.concatenate([x,m/.05])
    def un(x): return o.GG.solve(o.G@(x[:nE]*.05)),x[nE]*1e-3,o.cen(x[a:b].reshape(-1,5)*.01),o.cen(x[b:c]*2e-3),o.proj(x[c:dz]*.05)
    def fun(x,T,tb):
        m=x[dz:]*.05; ba=o.barrier(m)
        if ba is None or not o.setM(sum(p*q for p,q in zip(m,BM))): return 1e10,np.zeros_like(x)
        val,gv,gl,gmu,geta,gf,DM,_=o.boundM(*un(x),T); gm=(np.array([(DM*q).sum() for q in BM])+tb*ba[1])*(0. if FIX else 1.)
        return -val-tb*ba[0],-np.concatenate([o.G.T@o.GG.solve(gv)*.05,[gl*1e-3],o.cen(gmu).ravel()*.01,o.cen(geta)*2e-3,o.proj0(gf)*.05,gm*.05])
    FIX='--fixM' in sys.argv
    if '--test' in sys.argv:
        g=np.random.default_rng(0); f0,g0=fun(x,1e-4,1e-4); print('start',-f0)
        for lo,hi in ((0,nE),(nE,a),(a,b),(b,c),(c,dz),(dz,len(x))): d=np.zeros_like(x); d[lo:hi]=g.normal(size=hi-lo)*1e-5; print((fun(x+d,1e-4,1e-4)[0]-fun(x-d,1e-4,1e-4)[0])/2,g0@d)
        sys.exit()
    best=-9
    for T,tb,it in (((1e-3,1e-3,400),(3e-4,1e-3,400)) if '--cold' in sys.argv else ())+((1e-4,3e-4,300),(3e-5,1e-4,600),(1e-5,3e-5,1000),(3e-6,1e-5,2000),(1e-6,3e-6,4000),(3e-7,1e-6,8000))[(2 if '--warm' in sys.argv else 0):]:
        for rep in range(4):
            if time.time()-t0>tl: break
            r=lbfgs(fun,x,(T,tb),it//4); x=r.x; M=sum(p*q for p,q in zip(x[dz:]*.05,BM)); o.setM(M); ex=o.boundM(*un(x))[0]; print('T %.0e barrier %.0e its %d smoothed %.6f bound %.6f worst Fourier value %.1e  %.0fs'%(T,tb,r.nit,-r.fun,ex,max(qk(M,k) for k in finew),time.time()-t0),flush=True)
            if ex>best: best=ex; np.savez(out,x=x,best=best,M=M)
    print('best bound',best)
