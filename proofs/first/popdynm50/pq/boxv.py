"""pq/boxv.py cert.npz link i j n seconds [out.json] : VALIDATED proof that one link of the popdynm certificate is positive definite for all tau in [i/n,j/n] (n a power of 2) and all theta in [0,1].
Certificate (all numbers exact doubles): B, S_1..S_7, M_1..M_7, v.  Q_s(x)=(1,B'x)S_s(1,B'x)' - M_s|x|^2.  Link s: |obs residual of stage s|^2 + Q_s(out) - Q_{s-1}(in) >= 0 on (1,x,c0); link 1 has -v.
Scalar functions of tau: python-flint balls (Taylor coefficients, Cauchy bound for the tail on a circle without poles).  Matrix products: doubles with entrywise a-priori rounding bounds (|fl(AB)-AB| <= g_n |A||B|).
Positive definiteness: congruence with V*T(s,t) (V nonsingular, T unit triangular up to order), Bernstein control matrices, floating Cholesky of the matrix minus a shift (Rump)."""
import sys, json, time, numpy as np
from math import comb, inf
from fractions import Fraction
from flint import arb, acb, arb_series, ctx
ctx.prec=80; K=7; ctx.cap=K+1; SC=10.; u=2.**-53
def gm(n): return 1.01*n*u
T1=arb('0.21132486540518711775','1e-14'); T2=arb('0.78867513459481288225','1e-14')      # contains the exact nodes and the rounded decimals of the model file
def scalars(q,h,one):
    p=one-q; a=p+q*T1; b=p*T1+q*(T1*T1/2); c=p+q*T2; d=p*T2+q*(T2*T2/2); D=one/(a*d-b*c); A=[[D*d,-(D*b)],[-(D*c),D*a]]
    wv=[-(q*(A[i][0]+A[i][1])) for i in (0,1)]; wU=[[p*A[i][j]*h for j in (0,1)] for i in (0,1)]; H=arb(1)/2; h1=arb('0.5','1e-14'); h2=arb('0.125','1e-14'); e1=arb('1','1e-14'); e2=arb('0.5','1e-14')      # h1,h2,e1,e2: observation weights inside an element and at the end; the model file rounds them (.0999999999999996 for .1 and so on)
    R=one+wv[0]+wv[1]*H; be=[wU[0][j]+wU[1][j]*H for j in (0,1)]; al=[-(wv[0]+wv[1]*t)/h for t in (T1,T2)]; ga=[[one*(1 if i==j else 0)-(wU[0][j]+wU[1][j]*t)/h for j in (0,1)] for i,t in enumerate((T1,T2))]
    return R,al,be,ga,{0:one,1:one+wv[0]*h1+wv[1]*h2,2:one+wv[0]*e1+wv[1]*e2},{0:[one*0,one*0],1:[wU[0][j]*h1+wU[1][j]*h2 for j in (0,1)],2:[wU[0][j]*e1+wU[1][j]*e2 for j in (0,1)]}
def fl(s):      # power series -> doubles and radii
    m=np.zeros(K+1); r=np.zeros(K+1); c=s.coeffs()
    for k in range(min(K+1,len(c))): x=c[k]; m[k]=float(x.mid()); r[k]=float((x-arb(m[k])).abs_upper())*(1+1e-12)
    return m,r
def up(x): return float(x.abs_upper())*(1+1e-12)
class Box:
    def __init__(s,f,st):
        d=np.load(f); s.NE=int(d['NE']); s.nu=2*s.NE; s.B=d['B']; n=s.n=s.B.shape[1]; s.st=st; s.v=float(d['v']); s.N=s.nu+2; s.h=arb(10)/s.NE; s.r=(2*s.NE)**.5; s.exr=float(s.r).is_integer()
        assert s.exr or s.NE==200, 'sqrt(2NE) must be exact'
        s.Y=d['Y'][:,st-1]                  # observations /1e4 as doubles (relative error <= 2u)
        S,M=d['S'],d['M']; nr=21+(n+1+s.nu if st<8 else 0); s.nr=nr; J=np.zeros((nr,nr)); J[:21,:21]=np.eye(21)
        if st<8: J[21:22+n,21:22+n]=S[st-1]; J[22+n:,22+n:]=-M[st-1]*np.eye(s.nu)
        assert (J==J.T).all(); s.J=J; s.aJ=abs(J); s.Jn=s.aJ.sum(1).max()*(1+1e-10); s.nB=float(np.linalg.norm(s.B))*(1+1e-10)
        g=np.linalg.norm(s.B.T@s.B-np.eye(n)); s.nB2=(1+g+1e-10)**.5     # spectral norm of B
        Q=np.zeros((s.N,s.N)); EQ=np.zeros((s.N,s.N))
        if st==1: Q[0,0]=s.v
        else:
            Zi=np.zeros((n+1,s.N)); Zi[0,0]=1; Zi[1:,1:-1]=s.B.T; SZ=S[st-2]@Zi; Q=Zi.T@SZ; Q=.5*(Q+Q.T); EQ=3*gm(n+2)*(abs(Zi).T@(abs(S[st-2])@abs(Zi))); i=np.arange(1,s.nu+1); Q[i,i]-=M[st-2]; EQ[i,i]+=2*u*(abs(Q[i,i])+M[st-2])
        s.idx=np.arange(s.N) if st>1 else np.array([0,s.N-1]); I=np.ix_(s.idx,s.idx); s.Q=Q[I]; s.EQ=EQ[I]; s.nn=len(s.idx); m=np.zeros(s.nn); 
        if st>1: m[1:-1]=1
        s.xx=np.outer(m,m); s.xr=np.outer(m,1-m)+np.outer(1-m,m); s.rr=np.outer(1-m,1-m); e=np.arange(s.NE); s.df=e[:,None]-e[None,:]; s.it=[(s.NE*i//20,2*(s.NE*i%20)//20) for i in range(20)]+[(s.NE-1,2)]; assert all((s.NE*i%20)*2%20==0 for i in range(21)); s.bern={}; s.cnt=0
        # poles of the maps: zeros of det(tau)
        s.pol=(arb(9)/7,arb(3)/49); import os; g_=f'pq/disc{s.NE}.json'; s.tab=json.load(open(g_)) if os.path.exists(g_) else None
    def Bm(s,d):
        if d not in s.bern:
            A=np.zeros((d+1,d+1))       # exact rationals, rounded once (|entries| <= 1, so each entry is off by at most u)
            for k in range(d+1):
                m=[Fraction(comb(k,i)*2**i*(-1)**(k-i)) if i<=k else Fraction(0) for i in range(d+1)]
                for j in range(d+1): A[j,k]=float(sum(Fraction(comb(j,i),comb(d,i))*m[i] for i in range(j+1)))
            assert abs(A).max()<=1
            s.bern[d]=A
        return s.bern[d]
    def disc(s,i,rho,arcs):
        """validated bounds (x2,o2) of the squared Frobenius norms of the tau-dependent parts of X and O on |tau-i/128|<=rho (column scale 1); None if a pole is not excluded"""
        t0=i/128
        if not ((s.pol[0]-t0)**2+s.pol[1] > (arb(rho)+arb('1e-9'))**2): return None
        NE=s.NE; b2=[0.,0.]; rad=2*np.sin(np.pi/(2*arcs))*rho*(1+1e-9)+1e-15
        for k in range(arcs//2+1):      # upper half circle; the functions are real on the real line
            a=np.pi*2*k/arcs; z=acb(arb(t0+rho*np.cos(a),rad),arb(rho*np.sin(a),rad)); R,al,be,ga,ov,oU=scalars(z,s.h,acb(1)); R=up(R); A=sum(up(x)**2 for x in al); Be=sum(up(x)**2 for x in be); g=sum(up(x)**2 for w in ga for x in w); W=max(1.,up(ov[1])**2,up(ov[2])**2); wu=max(sum(up(x)**2 for x in oU[i]) for i in (1,2))
            P=np.cumprod(np.r_[1.,np.full(NE,R*R)])*(1+1e-12); cnt=np.arange(NE-1,0,-1); b2[0]=max(b2[0],NE*g+A*Be*(cnt*P[:NE-1]).sum()+A*P[:NE].sum()/(2*NE)); b2[1]=max(b2[1],21*2*NE*(W*Be*P[:NE].sum()+wu)+21*W*P.max())
        return [float(x)*(1+1e-9) for x in b2]
    def tailb(s,t0,r):
        i=int(round(t0*128)); d=abs(t0-i/128)*(1+1e-9); best=inf
        for rho,v in s.tab[str(i)].items():
            rh=float(rho)-d
            if v is None or not rh>1.5*r: continue
            x=r/rh; Hm=(v[1]+((1+s.nB2**2)*v[0] if s.st<8 else 0))**.5; best=min(best,Hm*x**(K+1)/(1-x)*(1+1e-9))
        return best
    def maps(s,t0,r):
        q=arb_series([arb(t0),arb(r)]); one=arb_series([1]); R,al,be,ga,ov,oU=scalars(q,s.h,one); NE=s.NE; pw=[one]
        for e in range(NE): pw.append(pw[-1]*R)
        nu=s.nu; X=np.zeros((K+1,nu,s.N)); eX=np.zeros_like(X); O=np.zeros((K+1,21,s.N)); eO=np.zeros_like(O); lo=s.df>0; sr=arb(1)/arb(2*NE).sqrt(); ra=arb(2*NE).sqrt()
        aw=[[fl(al[i]*sr*w) for w in pw[:NE]] for i in (0,1)]; x0=np.array([[a[0][0] for a in aw[i]] for i in (0,1)]); c=2.**np.round(np.log2(1/(1+np.linalg.norm(x0))))
        for i in (0,1):
            for e in range(NE): X[:,2*e+i,-1]=c*aw[i][e][0]; eX[:,2*e+i,-1]=c*aw[i][e][1]
            for j in (0,1):
                ab=al[i]*be[j]; t=[fl(ab*w) for w in pw[:NE]]; gg=fl(ga[i][j])
                for D,w in ((X,0),(eX,1)): tt=np.array([y[w] for y in t]); Bk=np.where(lo[...,None],tt[np.maximum(s.df-1,0)],0.); Bk[np.arange(NE),np.arange(NE)]=gg[w]; D[:,i::2,1+j:1+nu:2]=np.moveaxis(Bk,2,0)
        for h2 in (0,1,2):
            a=[fl(ov[h2]*w) for w in pw]; o=[[fl(ov[h2]*be[j]*ra*w) for w in pw[:NE]] for j in (0,1)]; dd=[fl(oU[h2][j]*ra) for j in (0,1)]
            for k,(e,hh) in enumerate(s.it):
                if hh!=h2: continue
                for D,w in ((O,0),(eO,1)):
                    D[:,k,-1]=c*a[e][w]
                    for j in (0,1):
                        for e2 in range(e): D[:,k,1+j+2*e2]=o[j][e-e2-1][w]
                        if e<NE: D[:,k,1+j+2*e]=dd[j][w]
        O[0,:,0]=-s.Y; eO[0,:,0]=2.1*u*abs(s.Y); H=np.zeros((K+1,s.nr,s.N)); E=np.zeros_like(H); H[:,:21]=O; E[:,:21]=eO
        if s.st<8: H[0,21,0]=1; H[:,22:22+s.n]=s.B.T@X; E[:,22:22+s.n]=(1+1e-10)*(gm(nu+2)*(abs(s.B).T@abs(X))+abs(s.B).T@eX); H[:,22+s.n:]=X; E[:,22+s.n:]=eX
        return H,E,s.tailb(t0,r),c
    def prep(s,t0,r):
        H,E,eta,c=s.maps(t0,r); H=H[:,:,s.idx]; E=E[:,:,s.idx]; n=s.nn; aH=abs(H); JH=s.J@H; aJH=s.aJ@aH; JE=s.aJ@E; G=np.zeros((K+1,n,n)); EG=np.zeros((K+1,n,n)); hn=np.linalg.norm(aH+E,axis=(1,2))*(1+1e-10); g=2*gm(s.nr+4)
        for j in range(K+1):
            for a in range(j//2+1):
                b=j-a; m=H[a].T@JH[b]; e=g*(aH[a].T@aJH[b])+aH[a].T@JE[b]+E[a].T@(aJH[b]+JE[b])
                if a==b: G[j]+=.5*(m+m.T); EG[j]+=.5*(e+e.T)
                else: G[j]+=m+m.T; EG[j]+=e+e.T
        tail=s.Jn*(sum(hn[a]*hn[b] for a in range(K+1) for b in range(K+1) if a+b>K)+2*hn.sum()*eta+eta*eta)*(1+1e-9); return G,EG*(1+1e-9)+8*u*abs(G),tail
    def box(s,P0,th0,q):
        s.cnt+=1; G,EG,tail=P0; n=s.nn
        if not np.isfinite(tail): return False,1.
        if s.st>1: cf=[th0*th0*s.xx+th0*s.xr+s.rr,2*th0*q*s.xx+q*s.xr,q*q*s.xx]
        else: cf=[np.ones((n,n))]
        L=np.array([G*c for c in cf]); EL=sum((EG*c).sum(0) for c in cf)+8*u*abs(L).sum((0,1)); L[0,0]-=s.Q; EL+=s.EQ+4*u*(abs(L[0,0])+abs(s.Q)); w,V=np.linalg.eigh(.5*(L[0,0]+L[0,0].T))
        if w[0]<=2*tail: return False,w[0]
        dV=np.linalg.norm(V.T@V-np.eye(n))+1e-10; assert dV<.5      # V nonsingular
        aV=abs(V); aL=abs(L).sum((0,1)); EP=(3*gm(n+3))*(aV.T@(aL@aV))+aV.T@(EL@aV); L=V.T@L@V; L=.5*(L+np.swapaxes(L,2,3)); up_=np.triu(np.ones((n,n)),1).T
        T=[(0,0,None),(0,1,-(L[0,1]*up_)/w[:,None])]
        if s.st>1: T.append((1,0,-(L[1,0]*up_)/w[:,None]))
        aT=np.eye(n)+sum(abs(x) for _,_,x in T[1:]); dt=4 if s.st>1 else 0; ds=K+2; M1=np.zeros((dt+1,ds+1,n,n)); P=np.zeros_like(M1)
        for l,j,x in T: M1[l:l+len(L),j:j+K+1]+=L if x is None else L@x
        for l,j,x in T:
            if x is None: P+=M1
            else: P[l:,j:]+=(x.T@M1[:dt+1-l,:ds+1-j])
        aL=abs(L).sum((0,1)); EP=aT.T@(EP@aT)+(3*gm(n+8))*(aT.T@(aL@aT)); sc=w**-.5; C=np.einsum('al,bj,ljik->abik',s.Bm(dt),s.Bm(ds),P,optimize=True).reshape(-1,n,n); C=C*sc[:,None]*sc; C=.5*(C+np.swapaxes(C,1,2))
        EP=(EP+gm(4*(dt+ds+8))*abs(P).sum((0,1)))*sc[:,None]*sc; e1=.5*(EP+EP.T).sum(1).max()      # entrywise part: norm of the symmetric nonnegative matrix <= largest row sum
        e2=tail*(1+dV)*np.linalg.norm(aT*sc)**2                      # spectral part: tail*|V T S|^2
        sh=(e1+e2)*(1+1e-9)+3*gm(n+3)*(n+1)*max(1.,C[:,np.arange(n),np.arange(n)].max()); s.sh=sh
        if not sh<1: return False,w[0]
        try: np.linalg.cholesky(C-sh*np.eye(n)); return True,w[0]
        except np.linalg.LinAlgError: return False,w[0]
def cover(b,i,j,n,TL,k0=7,rmin=1e-7,rec=None):
    """all boxes have dyadic ends, so centres and half widths are exact doubles"""
    t0=time.time(); m=max(n,2**k0); f=m//n; W=[(a/m,(a+1)/m,[(.5,.5)]) for a in range(i*f,j*f)][::-1]; bx=0; mn=inf; rs=1.; ms=0.; bad=[]
    while W and time.time()-t0<TL:
        a,c,th=W.pop(); m,r=(a+c)/2,(c-a)/2; P0=b.prep(m,r); carry=[]; S=list(th)
        while S:
            t,q=S.pop(); ok,w=b.box(P0,t,q); mn=min(mn,w)
            if ok:
                bx+=1; rs=min(rs,r); ms=max(ms,b.sh)
                if rec is not None: rec.append((m,r,t,q))
                continue
            if w<=0: bad.append((float(m),float(t),float(w)))
            if b.st>1 and w>2*P0[2]:
                (S if q>4*r else carry).extend([(t-q/2,q/2),(t+q/2,q/2)])
            else: carry.append((t,q))
        if bad or (carry and r<rmin): bad.append((float(m),float((carry or [(0,0)])[0][0]),-9.)); break
        if carry: W+=[(m,c,carry),(a,m,carry)]
    return dict(link=b.st,lo=i/n,hi=j/n,proved=not W and not bad,boxes=bx,tried=b.cnt,min_centre=float(mn),smallest_r=float(rs),largest_shift=float(ms),bad=bad[:3],seconds=round(time.time()-t0,1))
RHOS=(.28,.2,.14,.1,.07,.05,.035,.02,.01)
def _t(a): f,i=a; b=Box(f,8); return i,{str(r):b.disc(i,r,1536 if r>.15 else 768) for r in RHOS}
if __name__=='__main__' and sys.argv[2]=='table':
    from multiprocessing import get_context
    b=Box(sys.argv[1],8)
    with get_context('spawn').Pool(8) as W: D=dict(W.imap_unordered(_t,[(sys.argv[1],i) for i in range(129)]))
    json.dump({str(i):D[i] for i in sorted(D)},open(f'pq/disc{b.NE}.json','w')); print('table written',len(D)); sys.exit()
if __name__=='__main__':
    f,st,i,j,n,TL=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]); b=Box(f,st); r=cover(b,i,j,n,TL); print(json.dumps(r),flush=True)
    if len(sys.argv)>7: open(sys.argv[7],'a').write(json.dumps(r)+'\n')
