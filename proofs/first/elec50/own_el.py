"""own check of the three-point inequality g <= (1+eps) f for all triples (no code shared with tp3*.py). Triples: sides a<=b<=c, angle p between a and b.
g from the definition: own Legendre recurrence; pair part as cosine series. Blocks: Chebyshev interpolation, degree P; cells: Bernstein coefficients with de Casteljau halving (not Chebyshev sums).
Interpolation error: allowance from the last two coefficient layers, compared with the true error at random points of every block.   python own_el.py CERT EPS PART PARTS"""
import sys,time,numpy as np,numba as nb; from math import comb
z=np.load(sys.argv[1]); eps=float(sys.argv[2]); part,parts=int(sys.argv[3]),int(sys.argv[4]); N,dL,K=(int(z[k]) for k in('N','dL','d3')); a_=z['a']; assert (a_[1:]>=0).all(); n1=K+1
FF=np.zeros((n1,n1,n1)); GG=np.zeros((n1,n1,n1))
for k in range(n1): g=z['G%d'%k]; FF[k,:n1-k,:n1-k]=g@g.T
AL=np.zeros((n1,n1)); BE=np.zeros((n1,n1)); D0=np.zeros(n1)
for k in range(n1):
    D0[k]=np.sqrt((2*k+1)/2*np.prod([(2*j-1)/(2*j) for j in range(1,k+1)]))
    for l in range(k+1,n1): AL[k,l]=np.sqrt((4*l*l-1)/(l*l-k*k)); BE[k,l]=np.sqrt(((l-1)**2-k*k)/(4*(l-1)**2-1)) if l>k+1 else 0
@nb.njit(cache=False)
def leg(c,s,out):
    q=1.
    for k in range(n1):
        p1=D0[k]*q; p0=0.; out[k,0]=p1
        for l in range(k+1,n1): p=AL[k,l]*(c*p1-BE[k,l]*p0); p0=p1; p1=p; out[k,l-k]=p
        q*=s
def LV(th): o=np.zeros((n1,n1)); leg(np.cos(th),np.sin(th),o); return o
# pair part: cosine series of degree M, from values at Chebyshev angles
M=max(dL,2*K); th=(np.arange(M+1)+.5)*np.pi/(M+1); L1=LV(0.)[0]; pv=[]; ev=[]
B=((N*N-N)*a_[0]-N*a_[1:].sum()-N/(3*(N-2))*(L1@FF[0]@L1))/2
def pairval(t):
    L=LV(t); E=sum(L[k]@FF[k]@L[k] for k in range(n1)); return np.polynomial.legendre.legval(np.cos(t),a_)+(2*L[0]@FF[0]@L1+E)/(3*(N-2)),E
pv=np.array([pairval(t)[0] for t in th]); PC=2/(M+1)*np.cos(np.outer(np.arange(M+1),th))@pv; PC[0]/=2
g_=np.linspace(0,np.pi,2000); pe=np.array([pairval(t) for t in g_]); assert np.abs(np.cos(np.outer(g_,np.arange(M+1)))@PC-pe[:,0]).max()<1e-9; S=1.01*(3*np.abs(pe[:,0]).max()+pe[:,1].max())
@nb.njit(fastmath=False)
def pr(c):
    b1=0.;b2=0.
    for j in range(M,0,-1): b1,b2=PC[j]+2*c*b1-b2,b1
    return PC[0]+c*b1-b2
@nb.njit
def gpt(a,b,p,Wa,Wb,Lb,L):      # Wa=L(a)F, Wb=L(b)F
    ca,cb,sa,sb=np.cos(a),np.cos(b),np.sin(a),np.sin(b); cp,sp=np.cos(p),np.sin(p); cc=ca*cb+sa*sb*cp; cc=min(1.,max(-1.,cc))
    # vertices: x between a and b; y at the end of a; w at the end of b. angle at y from (cos b - cos a cos c , sin b sin a sin p): own atan2 forms
    v1=sb*sp; v2=cb*sa-sb*ca*cp; sc=np.sqrt(v1*v1+v2*v2); hy=np.arctan2(v1,v2); hw=np.arctan2(sa*sp,ca*sb-sa*cb*cp); leg(cc,sc,L); r=pr(ca)+pr(cb)+pr(cc); T=0.
    for k in range(n1):
        s1=0.;s2=0.;s3=0.
        for l in range(n1-k): s1+=Wa[k,l]*Lb[k,l]; s2+=Wa[k,l]*L[k,l]; s3+=Wb[k,l]*L[k,l]
        T+=s1*np.cos(k*p)+s2*np.cos(k*hy)+s3*np.cos(k*hw)
    return r+T/3, 2*np.sin(np.arctan2(sc,cc)/2)
@nb.njit
def WL(t):
    o=np.zeros((n1,n1)); leg(np.cos(t),np.sin(t),o); w=np.zeros((n1,n1))
    for k in range(n1):
        for i in range(n1-k):
            if o[k,i]!=0:
                for j in range(n1-k): w[k,j]+=o[k,i]*FF[k,i,j]
    return o,w
@nb.njit
def phi(a,b,p,Wa,Wb,Lb,L): g,d=gpt(a,b,p,Wa,Wb,Lb,L); return (1+eps)*(1/(2*np.sin(a/2))+1/(2*np.sin(b/2))+1/d)-g
P=14; Q=8; xn=np.cos((np.arange(P+1)+.5)*np.pi/(P+1)); TV=2/(P+1)*np.cos(np.outer(np.arange(P+1),np.arccos(xn))); TV[0]/=2
def sub(lo,hi): x=np.cos((np.arange(P+1)+.5)*np.pi/(P+1)); return TV@np.polynomial.chebyshev.chebvander((lo+hi)/2+(hi-lo)/2*x,P)
SU=np.array([sub(-1+.5*i,-.5+.5*i) for i in range(4)])
C2B=np.zeros((Q+1,Q+1))
for j in range(Q+1):
    c=np.polynomial.chebyshev.cheb2poly(np.eye(Q+1)[j]); c=np.r_[c,np.zeros(Q+1-len(c))]      # in x; x=2u-1
    pu=np.polynomial.polynomial.Polynomial(c)(np.polynomial.polynomial.Polynomial([-1,2])).coef; pu=np.r_[pu,np.zeros(Q+1-len(pu))]
    for i in range(Q+1): C2B[i,j]=sum(comb(i,m)/comb(Q,m)*pu[m] for m in range(i+1))
@nb.njit
def values(a0,ra,b0,rb,h0,rh):
    m=P+1; V=np.zeros((m,m,m)); L=np.zeros((n1,n1)); la=[WL(a0+ra*x) for x in xn]; lb=[WL(b0+rb*x) for x in xn]
    for i in range(m):
        for j in range(m):
            for k in range(m): V[i,j,k]=phi(a0+ra*xn[i],b0+rb*xn[j],h0+rh*xn[k],la[i][1],lb[j][1],lb[j][0],L)
    return V
@nb.njit
def onept(a,b,p): L=np.zeros((n1,n1)); la=WL(a); lb=WL(b); return phi(a,b,p,la[1],lb[1],lb[0],L)
@nb.njit
def cmax(a,ra,b,rb,p,rp): # upper bound of the third side on a cell
    c=np.arccos(min(1.,max(-1.,np.cos(a)*np.cos(b)+np.sin(a)*np.sin(b)*np.cos(p)))); s=1. if a+ra>np.pi/2 else np.sin(a+ra); return c+ra+rb+rp*s
@nb.njit
def cellrun(B0,e,X0,wmin,maxc):
    q=Q+1; sb=[B0]; sx=[X0]; n=0; low=1e9
    while len(sb):
        C=sb.pop(); x=sx.pop(); n+=1
        if n>maxc: return n,1,low,x
        if x[1]+x[4]<x[0]-x[3] or cmax(x[0],x[3],x[1],x[4],x[2],x[5])<x[1]-x[4]: continue
        mn=C.min()
        if mn>e: low=min(low,mn-e); continue
        if max(x[3],x[4],x[5])<wmin: return n,2,mn,x
        v0=0.;v1=0.;v2=0.
        for i in range(q):
            for j in range(q):
                for k in range(q):
                    if i<q-1: v0=max(v0,abs(C[i+1,j,k]-C[i,j,k]))
                    if j<q-1: v1=max(v1,abs(C[i,j+1,k]-C[i,j,k]))
                    if k<q-1: v2=max(v2,abs(C[i,j,k+1]-C[i,j,k]))
        d=0 if v0>=v1 and v0>=v2 else 1 if v1>=v2 else 2; A=C.copy(); R=C.copy()
        for r in range(1,q):
            for i in range(q-1,r-1,-1):
                if d==0: A[i]=.5*(A[i]+A[i-1])
                elif d==1: A[:,i]=.5*(A[:,i]+A[:,i-1])
                else: A[:,:,i]=.5*(A[:,:,i]+A[:,:,i-1])
        for r in range(1,q):
            for i in range(0,q-r):
                if d==0: R[i]=.5*(R[i]+R[i+1])
                elif d==1: R[:,i]=.5*(R[:,i]+R[:,i+1])
                else: R[:,:,i]=.5*(R[:,:,i]+R[:,:,i+1])
        y=x.copy(); y[3+d]/=2; w=y.copy(); y[d]-=y[3+d]; w[d]+=w[3+d]; sb.append(A); sx.append(y); sb.append(R); sx.append(w)
    return n,0,low,X0
if __name__=='__main__':
    t0=time.time(); lo=2*np.arcsin(1/(2*(S-1))); DG=np.pi/180; E=[lo]
    while E[-1]<2*np.pi/3: E.append(min(2*np.pi/3+1e-9,E[-1]+min(4*DG,.3*E[-1])))
    J=[]; 
    for i in range(len(E)-1):
        b=E[i]
        while b<np.pi-1e-12: bh=min(np.pi,b+min(4*DG,.3*b)); J.append((E[i],E[i+1],b,bh)); b=bh
    J=J[part::parts]; rg=np.random.default_rng(part); nbk=0; ncell=0; bad=[]; worst=0; emax=0; low=1e9; print('B %.6f bound %.6f S %.2f smallest side %.3f deg columns %d'%(B,B/(1+eps),S,lo/DG,len(J)),flush=True)
    for (al,ah,bl,bh) in J:
        a0,ra,b0,rb=(al+ah)/2,(ah-al)/2,(bl+bh)/2,(bh-bl)/2; hs=np.linspace(0,np.pi,46)
        for pl,ph in zip(hs[:-1],hs[1:]):
            h0,rh=(pl+ph)/2,(ph-pl)/2
            if cmax(a0,ra,b0,rb,h0,rh)<bl: continue
            V=values(a0,ra,b0,rb,h0,rh); C=np.einsum('ai,bj,ck,ijk->abc',TV,TV,TV,V,optimize=True); nbk+=1; A=np.abs(C); e=4*(A[P-1:].sum()+A[:,P-1:].sum()+A[:,:,P-1:].sum())+2e-9; x=rg.uniform(-1,1,3); tr=onept(a0+ra*x[0],b0+rb*x[1],h0+rh*x[2]); ip=np.einsum('a,b,c,abc',*[np.cos(np.arange(P+1)*np.arccos(q)) for q in x],C); worst=max(worst,abs(tr-ip)/e); emax=max(emax,e)
            if C[0,0,0]-(A.sum()-A[0,0,0])>e: low=min(low,C[0,0,0]-(A.sum()-A[0,0,0])-e); continue
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        X=np.array([a0+ra*(-.75+.5*i),b0+rb*(-.75+.5*j),h0+rh*(-.75+.5*k),ra/4,rb/4,rh/4]); D=np.einsum('ai,bj,ck,ijk->abc',SU[i],SU[j],SU[k],C,optimize=True) if False else np.tensordot(SU[k],np.tensordot(SU[j],np.tensordot(SU[i],C,(1,0)),(1,1)),(1,2)).transpose(2,1,0); T=D[:Q+1,:Q+1,:Q+1]; e2=e+np.abs(D).sum()-np.abs(T).sum(); emax=max(emax,e2); Bc=np.ascontiguousarray(np.einsum('ai,bj,ck,ijk->abc',C2B,C2B,C2B,T,optimize=True)); n,st,lw,xx=cellrun(Bc,e2,X,1e-5,400000); ncell+=n
                        if st: bad.append((st,lw,np.degrees(xx[:3]).round(3).tolist()))
                        else: low=min(low,lw)
    print('PART',part,parts,'blocks',nbk,'cells',ncell,'largest allowance %.1e'%emax,'largest (true interpolation error / allowance) %.2f'%worst,'smallest proved margin %.1e'%low,'not proved',len(bad),bad[:3],'ALL PROVED' if not bad else 'OPEN','%.0fs'%(time.time()-t0),flush=True)
