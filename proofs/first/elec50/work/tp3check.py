"""proof check of a three-point bound over ALL triples of points on the sphere (no sampling).
certificate: a_l (l=0..dL) and matrices G_k with F_k=G_k G_k' (so F_k is positive semidefinite by construction), a_l>=0 for l>=1.
statement checked: g(T)/(1+eps) <= f(u)+f(v)+f(t) for every triple, f=1/distance; then the energy of N points is at least B/(1+eps), B=[(N^2-N)a_0 - N sum_{l>=1} a_l - N/(3(N-2)) one'F_0 one]/2.
triples are (a,b,phi): sides a<=b<=c and phi between a and b.  on each block g and f are replaced by Chebyshev interpolants of degree P in each variable;
the error is bounded with |trig polynomial of degree D at x+iy| <= sup*exp(D|y|) and the standard estimate 4 M rho^-P/(rho-1) on a Bernstein ellipse.  the interpolant is then bounded below by subdivision.
python tp3check.py CERT.npz EPS K [I]      K processes; block column number I only"""
import sys,os,time; [os.environ.setdefault(v,'1') for v in('VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS')]
import numpy as np, numba as nb; sys.path[:0]=['work','.']; from tp3b import leg,P0
P=20; Q=8; DEG=np.pi/180; CMIN=float(os.environ.get('TP3CMIN','4e-4'))     # CMIN: half width (radians) at which a cell that is still open is given up as not proved; it cannot make a wrong bound pass
def nodes(p): return np.cos((np.arange(p+1)+.5)*np.pi/(p+1))
XN=nodes(P); C2V=np.cos(np.outer(np.arccos(XN),np.arange(P+1))); V2C=2/(P+1)*C2V.T; V2C[0]/=2; LAM=1+2/np.pi*np.log(P+1)
def submat(p,lo,hi):     # Chebyshev coefficients on [lo,hi] of T_j from [-1,1]
    x=nodes(p); T=np.cos(np.outer(np.arccos(x),np.arange(p+1))); M=2/(p+1)*T.T; M[0]/=2; return M@np.polynomial.chebyshev.chebvander((lo+hi)/2+(hi-lo)/2*x,p)
S4=[submat(P,-1+.5*i,-.5+.5*i) for i in range(4)]; HL,HR=submat(Q,-1,0),submat(Q,0,1)
class Cert:
    def __init__(s,fn):
        z=np.load(fn,allow_pickle=False); s.N,s.dL,s.d3=(int(z[k]) for k in('N','dL','d3')); s.a=z['a']; s.G=[z['G%d'%k] for k in range(s.d3+1)]; s.F=[g@g.T for g in s.G]; assert (s.a[1:]>=0).all(); N=s.N; one=leg(0,s.d3,np.array([1.]))[0]; s.one=one
        s.B=((N*N-N)*s.a[0]-N*s.a[1:].sum()-N/(3*(N-2))*one@s.F[0]@one)/2
        # pair part as one Legendre series: h(u)+[sum_k L_k F_k L_k+2 one F_0 L_0]/(3(N-2)), exact by Gauss quadrature
        m=2*s.d3+2; x,w=np.polynomial.legendre.leggauss(max(m,s.dL+1)+4); D=2*leg(0,s.d3,x)@s.F[0]@one; E=np.zeros(len(x))
        for k,F in enumerate(s.F): L=leg(k,s.d3,x); E+=((L@F)*L).sum(1)
        n=max(s.dL,2*s.d3); s.pc=(P0(n,x)*((D+E)/(3*(N-2)))[:,None]*w[:,None]).sum(0)*(2*np.arange(n+1)+1)/2; s.pc[:s.dL+1]+=s.a; s.pd=n
        # sup of |g|: |h|<=|a0|+sum a_l;  |Y|<=max_u E(u) by Cauchy-Schwarz;  max of the polynomials E, D of degree 2 d3 from a fine grid (Ehlich-Zeller)
        th=np.linspace(0,np.pi,8*2*s.d3+1); c=1/np.cos(np.pi/16); E=np.zeros(len(th))
        for k,F in enumerate(s.F): L=leg(k,s.d3,np.cos(th)); E+=((L@F)*L).sum(1)
        D=np.abs(2*leg(0,s.d3,np.cos(th))@s.F[0]@one).max()*c; E=E.max()*c; s.S1=3*(abs(s.a[0])+s.a[1:].sum()); s.S2=E+(E+D)/(N-2)
    def g(s,A,B,H):      # values on the tensor grid A x B x H
        ca,cb=np.cos(A),np.cos(B); sa,sb=np.sin(A),np.sin(B); t=np.clip(ca[:,None,None]*cb[None,:,None]+(sa[:,None]*sb[None])[...,None]*np.cos(H),-1,1); sh=t.shape; n=s.pd
        pu=P0(n,ca)@s.pc; pv=P0(n,cb)@s.pc; pt=(P0(n,t.ravel())@s.pc).reshape(sh); r=pu[:,None,None]+pv[None,:,None]+pt; st=np.sqrt(np.maximum(1-t*t,1e-300))
        cy=np.clip((cb[None,:,None]-ca[:,None,None]*t)/(sa[:,None,None]*st),-1,1); cz=np.clip((ca[:,None,None]-cb[None,:,None]*t)/(sb[None,:,None]*st),-1,1)
        y0,y1,z0,z1=np.ones(sh),cy,np.ones(sh),cz
        for k,F in enumerate(s.F):
            La,Lb,Lt=leg(k,s.d3,ca),leg(k,s.d3,cb),leg(k,s.d3,t.ravel()).reshape(sh+(-1,)); Wa,Wb=La@F,Lb@F; r+=((Wa@Lb.T)[...,None]*np.cos(k*H)+y0*np.einsum('im,ijlm->ijl',Wa,Lt)+z0*np.einsum('jm,ijlm->ijl',Wb,Lt))/3; y0,y1=y1,2*cy*y1-y0; z0,z1=z1,2*cz*z1-z0
        return r,t
RHO=np.exp(np.linspace(.05,4.5,300))
def egeo(M,rho): return 4*M*rho**(-P)/(rho-1)
def etrig(S,D,r): return min(egeo(S*np.exp(np.minimum(D*r*(RHO-1/RHO)/2,600)),RHO))
def einv(x0,r):          # 1/(2 sin(x/2)) on an interval with centre x0, half width r; |sin(z/2)|>=sin(Re z/2)
    m=x0-r*(RHO+1/RHO)/2; M_=x0+r*(RHO+1/RHO)/2; ok=(m>0)&(M_<2*np.pi); q=RHO[ok]; return min(egeo(1/(2*np.minimum(np.sin(m[ok]/2),np.sin(M_[ok]/2))),q))
def ec(cmin,r,lip):      # 1/distance of the third side: Re(2-2t(z)) >= 2-2cos(c on the extended interval) - 2 lip_b (cosh y -1), lip bounds the change of c
    c=cmin-lip*r*(RHO+1/RHO)/2; y=r*(RHO-1/RHO)/2; m=np.where(c>0,2-2*np.cos(np.minimum(np.maximum(c,0),np.pi)),0)-2*(np.cosh(np.minimum(y,50))-1)*lip; ok=(c>0)&(m>1e-9); return min(egeo(1/np.sqrt(m[ok]),RHO[ok])) if ok.any() else 1e9
@nb.njit
def q1(c1,c2): return -c1*c1/(8*c2)-c2 if c2>0 and abs(c1)<4*c2 else c2-abs(c1)
@nb.njit
def third(a,b,p): return np.arccos(min(1.,max(-1.,np.cos(a)*np.cos(b)+np.sin(a)*np.sin(b)*np.cos(p))))
@nb.njit
def cells(C0,err0,box0,HL,HR,maxcells):
    """C0: Chebyshev coefficients (n,q,q,q); box0: centre and half width per variable. returns counts and the points where the sign could not be proved"""
    n,q=C0.shape[0],C0.shape[1]; cnt=0; skip=0; bad=[]; low=1e9; me=0.; stC=[C0[i].copy() for i in range(n)]; stE=[err0[i] for i in range(n)]; stB=[box0[i].copy() for i in range(n)]
    while len(stC):
        C=stC.pop(); e=stE.pop(); b=stB.pop(); cnt+=1
        if cnt>maxcells or len(bad)>300: bad.append((b[0],b[1],b[2],-9.)); break
        if b[1]+b[4]<b[0]-b[3]: skip+=1; continue                                    # b<a on the whole cell
        lip=min(1.,max(np.sin(min(b[0]+b[3],np.pi/2)),0.)); c=third(b[0],b[1],b[2]); cr=b[3]+b[4]+b[5]*lip
        if c+cr<b[1]-b[4]: skip+=1; continue                                          # c<b on the whole cell
        tot=0.; ax=np.zeros(3); me=max(me,e)
        for i in range(q):
            for j in range(q):
                for k in range(q):
                    v=abs(C[i,j,k]); 
                    if i+j+k==0: continue
                    tot+=v; ax[0]+=v*(i>0); ax[1]+=v*(j>0); ax[2]+=v*(k>0)
        uni=0.; lo=C[0,0,0]-e
        for (c1,c2) in ((C[1,0,0],C[2,0,0]),(C[0,1,0],C[0,2,0]),(C[0,0,1],C[0,0,2])): uni+=abs(c1)+abs(c2); lo+=q1(c1,c2)
        lo-=tot-uni
        if lo>0: low=min(low,lo); continue
        val=0.
        for i in range(0,q,2):
            for j in range(0,q,2):
                for k in range(0,q,2): val+=C[i,j,k]*(1-(i//2+j//2+k//2)%2*2)
        if val<e or max(b[3],b[4],b[5])<CMIN: bad.append((b[0],b[1],b[2],val)); continue
        d=int(np.argmax(ax))
        for h in range(2):
            H=HL if h==0 else HR; D=np.zeros((q,q,q))
            for m in range(q):
                for l in range(m,q):
                    w=H[m,l]
                    if w==0: continue
                    if d==0: D[m]+=w*C[l]
                    elif d==1: D[:,m]+=w*C[:,l]
                    else: D[:,:,m]+=w*C[:,:,l]
            nb_=b.copy(); nb_[3+d]/=2; nb_[d]+=(-1 if h==0 else 1)*nb_[3+d]; stC.append(D); stE.append(e); stB.append(nb_)
    return cnt,skip,bad,low,me
def f1(x): return 1/(2*np.sin(x/2))
def column(arg):
    fn,eps,alo,ahi=arg; c=Cert(fn); a0,ra=(alo+ahi)/2,(ahi-alo)/2; out=[0,0,0,0.,1e9]; bad=[]; b=alo
    while b<np.pi-1e-12:
        bh=min(np.pi,b+min(6*DEG,.4*max(b,alo))); b0,rb=(b+bh)/2,(bh-b)/2; np_=30; hs=np.linspace(0,np.pi,np_+1)
        for hlo,hhi in zip(hs[:-1],hs[1:]):
            h0,rh=(hlo+hhi)/2,(hhi-hlo)/2; lip=np.sin(min(ahi,np.pi/2)); cc=third(a0,b0,h0); cr=ra+rb+rh*lip
            if cc+cr<b: continue
            cmin=max(1e-9,third(max(alo,0),b0,hlo)-rb-(ahi-alo) if False else cc-cr); A,B,H=a0+ra*XN,b0+rb*XN,h0+rh*XN; g,t=c.g(A,B,H); D1,D2=c.dL,2*c.d3
            Phi=f1(A)[:,None,None]+f1(B)[None,:,None]+1/np.sqrt(np.maximum(2-2*t,1e-300))-g/(1+eps); eg=[etrig(c.S1,D1,r)+etrig(c.S2,D2,r) for r in(ra,rb,rh)]; ef=[ec(cmin,ra,1.),ec(cmin,rb,1.),ec(cmin,rh,lip)]
            e=(eg[0]+ef[0])+LAM*(eg[1]+ef[1])+LAM**2*(eg[2]+ef[2])+einv(a0,ra)+einv(b0,rb)+1e-11*(c.S1+c.S2); C=np.einsum('ai,bj,ck,ijk->abc',V2C,V2C,V2C,Phi,optimize=True); L=[];E=[];X=[]
            for i in range(4):
                Ci=np.tensordot(S4[i],C,(1,0))
                for j in range(4):
                    Cj=np.einsum('bj,ajk->abk',S4[j],Ci)
                    for k in range(4): D=np.einsum('ck,abk->abc',S4[k],Cj); K=D[:Q+1,:Q+1,:Q+1]; L.append(K.copy()); E.append(e+np.abs(D).sum()-np.abs(K).sum()); X.append([a0+ra*(-.75+.5*i),b0+rb*(-.75+.5*j),h0+rh*(-.75+.5*k),ra/4,rb/4,rh/4])
            n,s_,w,low,me=cells(np.array(L),np.array(E),np.array(X),HL,HR,400000); out[0]+=1; out[1]+=n; out[2]+=s_; out[3]=max(out[3],me); out[4]=min(out[4],low); bad+=w
        b=bh
    return alo,ahi,out,bad
if __name__=='__main__':
    fn,eps,K=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); c=Cert(fn); S=c.S1+c.S2; t0=time.time(); lo=2*np.arcsin(min(1,1/(2*(S/(1+eps)-1)))); E=[lo]
    while E[-1]<2*np.pi/3: E.append(min(2*np.pi/3+1e-9,E[-1]+min(6*DEG,.4*E[-1])))
    print('N',c.N,'dL',c.dL,'d3',c.d3,'value B %.6f'%c.B,'eps %.3e'%eps,'claimed bound B/(1+eps) %.6f'%(c.B/(1+eps)),'sup|g| <= %.2f'%S,'sides below %.2f degrees are covered by f>=sup|g|'%(lo/DEG),'columns',len(E)-1,flush=True); J=[(fn,eps,u,v) for u,v in zip(E[:-1],E[1:])]
    if len(sys.argv)>4: J=[J[int(q)] for q in sys.argv[4].split(',')]
    import multiprocessing as mp; tot=[0,0]; allbad=[]; em=0; lw=1e9
    with mp.Pool(K) as pool:
        for alo,ahi,o,bad in pool.imap_unordered(column,J): tot[0]+=o[0]; tot[1]+=o[1]; em=max(em,o[3]); lw=min(lw,o[4]); allbad+=bad; print('side %.2f-%.2f'%(alo/DEG,ahi/DEG),'blocks',o[0],'cells',o[1],'largest error allowance %.1e'%o[3],'not proved',len(bad),'' if not bad else 'worst %.2e at %s'%(min(b[3] for b in bad),np.round(np.degrees(min(bad,key=lambda b:b[3])[:3]),2)),'%.0fs'%(time.time()-t0),flush=True)
    if allbad: np.savez(fn[:-4]+'_bad.npz',P=np.array(allbad)[:,:3])
    print('RESULT',os.path.basename(fn),'blocks',tot[0],'cells',tot[1],'largest error allowance %.1e'%em,'cells not proved',len(allbad),('PROVED: energy of %d points >= %.6f'%(c.N,c.B/(1+eps))) if not allbad and len(sys.argv)<=4 else 'not proved' if allbad else 'part of the range only','%.0fs'%(time.time()-t0))
