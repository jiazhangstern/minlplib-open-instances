"""pq/second200.py cert/CASE.npz CASE state.json processes every offset seconds : SECOND, separate check of the certificates (every n-th group of boxes).  Shares no code with two/boxw.py.
Everything after the choice of the transformation W is ball arithmetic (python-flint); no hand-made rounding bounds.
Model constants are the decimals of the model files (popdynm50, 100, 200).  One stage, exit rate k, inflow w (values at the two collocation points of every element), k = tau/((1-tau)h):
   (1-tau)(a1+t_i a2) + (tau/h)(v + p_i a1 + q_i a2) = (1-tau) w_i ,   v_next = v+h a1+h/2 a2 ,   outflow_i = w_i-(a1+t_i a2)
Link s : |observations - data|^2 + Q_s(outflow) - Q_{s-1}(x) with w = theta x is a polynomial in s (tau=m+r s) and theta plus a remainder; it is positive definite if W(s,t)' L W(s,t) is, for ANY matrices W."""
import sys, json, time, numpy as np
from fractions import Fraction as F
from math import comb
from flint import arb, arb_mat, arb_series, fmpq, ctx
ctx.prec=90; KO=10       # orders 0..9 kept, order 10 enclosed (Taylor-Lagrange)
def dec(x,r=None): return arb(x) if r is None else arb(x,r)
TI=[dec('.21132486540519'),dec('.78867513459481')]
# per number of elements: element length h, h t_i, h t_i^2/2, (h, h/2) for the next element, weights at the middle and at the end of an element with the rounding of the file
MODEL={50:('.2',('.042264973081038','.157735026918962'),('.00446581987385217','.0622008467928142'),('.2','.1'),(('.1','1e-15'),('.025','1e-15')),(('.2','2e-15'),('.1','1e-15'))),
 100:('.1',('.021132486540519','.078867513459481'),('.00223290993692608','.0311004233964071'),('.1','.05'),None,(('.1','1e-15'),('.05','1e-15'))),
 200:('.05',('.0105662432702595','.0394337567297405'),('.00111645496846304','.0155502116982035'),('.05','.025'),None,(('.05','2e-15'),('.025','2e-15')))}
def stage(tau,NE):
    """rows as lists over (v0, w_0..w_{2NE-1}); entries power series"""
    h_,p_,q_,F_,H_,E_=MODEL[NE]; h=dec(h_); PI=[dec(x) for x in p_]; QI=[dec(x) for x in q_]; one=arb_series([1]); zero=arb_series([0]); p=one-tau; g=tau/h; a,b,c,d=p+g*PI[0],p*TI[0]+g*QI[0],p+g*PI[1],p*TI[1]+g*QI[1]; D=one/(a*d-b*c); I=[[d*D,-(b*D)],[-(c*D),a*D]]
    nu=2*NE; V=[one]+[None]*nu; out=[]; obs=[]; av=[-(g*(I[i][0]+I[i][1])) for i in (0,1)]; aw=[[p*I[i][j] for j in (0,1)] for i in (0,1)]; ov=[-(av[0]+TI[i]*av[1]) for i in (0,1)]
    # one element: value = (1+x av0+y av1) v + sum_j (x aw0j+y aw1j) w_j ; the factors are formed first, so that errors do not grow from element to element
    fac=lambda x,y:(one+x*av[0]+y*av[1],[x*aw[0][j]+y*aw[1][j] for j in (0,1)])
    full,half,end=fac(*[dec(x) for x in F_]),(fac(*[dec(*x) for x in H_]) if H_ else None),fac(*[dec(*x) for x in E_]); og=[[one*(1 if i==j else 0)-(aw[0][j]+TI[i]*aw[1][j]) for j in (0,1)] for i in (0,1)]
    def app(R,g,e,V): r=[None if x is None else R*x for x in V]; r[1+2*e]=g[0]; r[2+2*e]=g[1]; return r
    for e in range(NE):
        for i in (0,1): out.append(app(ov[i],og[i],e,V))
        for it in range(21):
            if it<20 and NE*it//20==e: obs.append(list(V) if NE*it%20==0 else app(*half,e,V))
        if e==NE-1: obs.append(app(*end,e,V))
        V=app(*full,e,V)
    assert len(obs)==21 and len(out)==nu; return out,obs
def coef(s,k):
    if s is None: return arb(0)
    c=s.coeffs(); return c[k] if k<len(c) else arb(0)
def mats(rows,ks): return [arb_mat([[coef(x,k) for x in r] for r in rows]) for k in ks]
def exact(A): return arb_mat([[arb(float(x)) for x in r] for r in np.atleast_2d(A)])
def mid(A,n,m): return np.array([float(x.mid()) for x in A.entries()]).reshape(n,m)
def mid_rad(A,n): z=np.array([float(x.rad()) for x in A.entries()]).reshape(n,n); return max(z.sum(0).max(),z.sum(1).max())
def absup(A): return [x.abs_upper() for x in A.entries()]
class Link:
    def __init__(s,f,st):
        d=np.load(f); s.st=st; s.NE=int(d['NE']); s.nu=2*s.NE; s.F=[exact(x) for x in d['F']]; s.v=arb(float(d['v']))
        raw=[[int(x) for x in l.split()] for l in open('runs/popdynm%d_data.txt'%s.NE)]; s.y=[arb(raw[i][st-1])/10000 for i in range(21)]; s.ra=arb(2*s.NE).sqrt(); s.N=s.nu+2; s.bern={}
    def qin(s):       # Q_{s-1}(x) on (1,x,c0)
        N=s.N
        if s.st==1: return arb_mat([[s.v if i==j==0 else arb(0) for j in range(N)] for i in range(N)])
        A=s.F[s.st-2]; return arb_mat([[A[i,j] if i<N-1 and j<N-1 else arb(0) for j in range(N)] for i in range(N)])
    def prep(s,m,r,np_=4):
        """coefficients G_0..G_(KO-1) (balls) of the outflow part for theta=1; the remainders are put into G_0"""
        N=s.N; nu=s.nu; ctx.cap=KO; out,obs=stage(arb_series([arb(m),arb(r)]),s.NE); ks=range(KO); X=mats(out,ks); O=mats(obs,ks)
        # order KO on the whole interval: Taylor-Lagrange coefficient enclosed on np_ small intervals that cover [m-r,m+r]
        ctx.cap=KO+1; rk=arb(r)**KO; XR=[arb(0)]*(nu*(nu+1)); OR=[arb(0)]*(21*(nu+1)); w=r/np_
        for i in range(-np_,np_,2):
            o2,b2=stage(arb_series([arb(m+(i+1)*w,w*(1+1e-12)),1]),s.NE); XR=[a.max(b) for a,b in zip(XR,absup(mats(o2,[KO])[0]*rk))]; OR=[a.max(b) for a,b in zip(OR,absup(mats(b2,[KO])[0]*rk))]
        big=max(float(x) if x.is_finite() else float('inf') for x in XR+OR)
        ctx.cap=KO; s.rem=(big,np_)
        def wide(R,a): return arb_mat(a,nu+1,[arb(0,x) for x in R])
        X[0]=X[0]+wide(XR,nu); O[0]=O[0]+wide(OR,21)
        HX=[];HO=[];HZ=[]
        for k in range(KO):
            x=X[k].tolist(); o=O[k].tolist()
            HX.append(arb_mat([[arb(0)]+[x[i][1+j] for j in range(nu)]+[x[i][0]/s.ra] for i in range(nu)]))
            HO.append(arb_mat([[-s.y[i] if k==0 else arb(0)]+[o[i][1+j]*s.ra for j in range(nu)]+[o[i][0]] for i in range(21)]))
            if s.st<8: bx=HX[-1].tolist(); HZ.append(arb_mat([[arb(1 if k==0 and j==0 else 0) for j in range(N)]]+bx))
        W=[(HO,HO,1)]
        if s.st<8: W+=[(HZ,[s.F[s.st-1]*z for z in HZ],1)]
        G=[arb_mat(N,N) for _ in range(2*KO-1)]
        for A,Bm,sg in W:
            At=[a.transpose() for a in A]
            for a in range(KO):
                for b in range(a,KO):
                    p=At[a]*Bm[b]; p=p if a==b else p+p.transpose(); G[a+b]=G[a+b]+p if sg==1 else G[a+b]-p
        T=[arb(0)]*(N*N)
        for g in G[KO:]: T=[x+y for x,y in zip(T,absup(g))]
        G[0]=G[0]+arb_mat(N,N,[arb(0,x.abs_upper()) for x in T]); return G[:KO]
    def bm(s,d):
        if d not in s.bern: s.bern[d]=[[(lambda q:arb(fmpq(q.numerator,q.denominator)))(sum((F(comb(j,i),comb(d,i))*comb(k,i)*2**i*(-1)**(k-i) for i in range(min(j,k)+1)),F(0))) for k in range(d+1)] for j in range(d+1)]
        return s.bern[d]
    def box(s,G,Q,t0,q):
        N=s.N; x=[1 if 0<i<N-1 else 0 for i in range(N)]; use=list(range(N)) if s.st>1 else [0,N-1]; n=len(use); t0=arb(t0); q=arb(q); c2=[t0*t0,2*t0*q,q*q]; c1=[t0,q,arb(0)]; c0=[arb(1),arb(0),arb(0)]; pw=(c0,c1,c2); nt=3 if s.st>1 else 1; L=[]
        for l in range(nt): L.append([arb_mat([[g[i,j]*pw[x[i]+x[j]][l] for j in use] for i in use]) for g in G])
        L[0][0]=L[0][0]-arb_mat([[Q[i,j] for j in use] for i in use])
        # choice of W in plain floating point; nothing below depends on its quality
        f=lambda A:(lambda z:.5*(z+z.T))(mid(A,n,n)); L0=f(L[0][0]); c=np.ones(n); c[-1]=min(1.,abs(L0[-1,-1])**-.5); w,V=np.linalg.eigh(L0*c[:,None]*c)
        if w[0]<=0: return False,'centre'
        V=c[:,None]*V; low=np.tril(np.ones((n,n)),-1); T=lambda A:-((V.T@f(A)@V)*low)/w[:,None]; sc=w**-.5; Ws=[(0,0,V*sc),(0,1,V@T(L[0][1])*sc)]+([(1,0,V@T(L[1][0])*sc)] if nt>1 else []); Ws=[(l,j,exact(A)) for l,j,A in Ws]
        dt=4 if nt>1 else 0; ds=KO+1; zero=arb_mat(n,n); M1=[[zero]*(ds+1) for _ in range(dt+1)]; P=[[zero]*(ds+1) for _ in range(dt+1)]
        for l,j,A in Ws:
            for a in range(nt):
                for b in range(KO): M1[a+l][b+j]=M1[a+l][b+j]+L[a][b]*A
        for l,j,A in Ws:
            At=A.transpose()
            for a in range(nt+(1 if nt>1 else 0)):
                for b in range(KO+1): P[a+l][b+j]=P[a+l][b+j]+At*M1[a][b]
        Bt,Bs=s.bm(dt),s.bm(ds); worst=1.
        for a in range(dt+1):
            R=[sum((P[l][j]*Bt[a][l] for l in range(1,dt+1)),P[0][j]*Bt[a][0]) for j in range(ds+1)]
            for b in range(ds+1):
                C=sum((R[j]*Bs[b][j] for j in range(1,ds+1)),R[0]*Bs[b][0]); cm=f(C); ra=mid_rad(C,n); de=3*ra+1e-9      # de: any positive number is allowed here
                if not de<.9: return False,'balls too wide %.1e'%ra
                try: K=np.linalg.cholesky(cm-de*np.eye(n))
                except np.linalg.LinAlgError: return False,'control matrix, balls %.1e'%ra
                K=exact(K); E=(C-K*K.transpose()).tolist(); mx=0.
                for i in range(n):     # C = KK' + de*I + rest ; C (symmetric) is positive definite if the rest has row sums below de
                    rs=sum(((E[i][j]-(de if i==j else 0)).abs_upper() for j in range(n)),arb(0)); cs=sum(((E[j][i]-(de if i==j else 0)).abs_upper() for j in range(n)),arb(0))
                    if not (rs<de and cs<de): return False,'rest %s'%rs.str(3)
                    mx=max(mx,float(rs.mid()))
                worst=min(worst,1-mx/de)
        return True,worst
def covered(bx):
    """the closed boxes cover [0,1]^2 : exact areas add up to 1 and no two overlap"""
    R=[(F(m)-F(r),F(m)+F(r),F(t)-F(q),F(t)+F(q)) for m,r,t,q in bx]
    if sum((b-a)*(d-c) for a,b,c,d in R)!=1 or any(a<0 or b>1 or c<0 or d>1 for a,b,c,d in R): return False
    R.sort()
    for i,x in enumerate(R):
        for y in R[i+1:]:
            if y[0]>=x[1]: break
            if max(x[2],y[2])<min(x[3],y[3]): return False
    return True
_L={}
def job(a):
    f,st,m,r,ths=a; t0=time.time()
    if (f,st) not in _L: _L.clear(); k=Link(f,st); _L[f,st]=(k,k.qin())
    k,Q=_L[f,st]; done=[]; bad=[]; todo=[(m,r,[tuple(x) for x in ths],0)]      # a box that does not pass is cut: first theta (twice), then tau (up to five times); the pieces cover the box exactly
    while todo:
        m1,r1,T,dep=todo.pop(); left=[(t,q,0) for t,q in T]; again=[]
        for np_ in (4,32,256):
            G=k.prep(m1,r1,np_); wide=[]
            while left:
                t,q,c=left.pop(); ok,w=k.box(G,Q,t,q)
                if ok: done.append((m1,r1,t,q,float(w)))
                elif 'wide' in str(w) or 'balls' in str(w) and float(w.split()[-1])>1e-4: wide.append((t,q,c))
                elif c<2 and st>1: left+=[(t-q/2,q/2,c+1),(t+q/2,q/2,c+1)]
                else: again.append((t,q,w))
            left=wide
            if not left: break
        again+=[(t,q,'balls too wide') for t,q,c in left]
        if again:
            if dep<5: todo+=[(m1-r1/2,r1/2,[x[:2] for x in again],dep+1),(m1+r1/2,r1/2,[x[:2] for x in again],dep+1)]
            else: bad+=[(m1,r1)+x for x in again]
    area=sum(F(z[1])*F(z[3]) for z in done); whole=F(r)*sum(F(q) for t,q in ths)
    return st,m,r,len(ths),done,bad,bool(area==whole),time.time()-t0
if __name__=='__main__':
    # second200.py cert.npz case state.json processes every offset seconds
    from multiprocessing import get_context
    import hashlib
    f,case,sf=sys.argv[1:4]; n,ev,off=map(int,sys.argv[4:7]); TL=float(sys.argv[7]); t0=time.time(); D=json.load(open(sf)); assert D['hash']==hashlib.sha256(open(f,'rb').read()).hexdigest()
    jj=int(case[1:]) if case[0]=='B' else 99; ok=True; nb=0; J=[]
    for st in range(1,9):
        lo,hi=(0,28) if st<jj else (28,32) if st==jj else (0,32); P={x['piece']:x['rec'] for x in D['R'] if x['link']==st and x['proved']}
        for i in range(lo,hi):
            ok&=i in P and covered([(float(F(m)*32-i),r*32,t,q) for m,r,t,q in P[i]]); nb+=len(P.get(i,[])); g={}
            for m,r,t,q in P.get(i,[]): g.setdefault((m,r),[]).append((t,q))
            J+=[(f,st,m,r,g[m,r]) for m,r in sorted(g)]
    print('case',case,'boxes',nb,'cover the case exactly:',ok,'groups',len(J),flush=True); J=J[off::ev]
    if ev>=10**6: sys.exit()
    d=b=0; w=1.
    with get_context('spawn').Pool(n) as W:
        for st,m,r,k,res,bad,whole,sec in W.imap_unordered(job,J,chunksize=1):
            d+=1; b+=bool(bad) or not whole; w=min([w]+[z[4] for z in res]); print('group',d,'of',len(J),'link',st,'tau',m,'+-',r,'boxes',k,'pieces',len(res),'BAD' if bad or not whole else 'ok',bad[:1],'%.0fs'%sec,flush=True)
            if time.time()-t0>TL: W.terminate(); break
    print('case',case,'groups checked',d,'of',len(J),'failed',b,'smallest margin %.3f'%w)
