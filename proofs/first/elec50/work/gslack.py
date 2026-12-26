"""slack 1 - lhs/rhs at many triples, double precision on the processor (replaces the graphics-processor version)"""
import numpy as np, numba as nb
@nb.njit(parallel=True,fastmath=True)
def go(P,FT,one,a,al,be,d0,d,N,c):
    n=len(P); out=np.empty(n); dL=len(a)-1; nf=len(c)
    for q in nb.prange(n):
        A,B,ph=P[q]; w=min(1.,max(-1.,np.cos(A)*np.cos(B)+np.sin(A)*np.sin(B)*np.cos(ph))); U=(np.cos(A),np.cos(B),w); S=(np.sin(A),np.sin(B),np.sqrt(max(0.,1-w*w)))
        L=np.zeros((3,d+1)); LF=np.zeros((3,d+1)); r=0.; h=0.; t=0.; pw=np.ones(3); co=np.empty(3); c0=np.ones(3); c1=np.empty(3)
        for i in range(3):
            u=U[i]; r+=1/np.sqrt(max(2-2*u,1e-300)); p0=1.; p1=u; h+=a[0]+a[1]*u
            for l in range(2,dL+1): p2=((2*l-1)*u*p1-(l-1)*p0)/l; p0=p1; p1=p2; h+=a[l]*p1
        for m in range(3):
            i,j,l=((0,1,2),(0,2,1),(1,2,0))[m]; co[m]=min(1.,max(-1.,(U[l]-U[i]*U[j])/max(S[i]*S[j],1e-150))); c1[m]=co[m]
        for k in range(d+1):
            m=d-k+1
            for i in range(3):
                u=U[i]; L[i,0]=pw[i]*d0[k]
                if m>1: L[i,1]=u*al[k,1]*L[i,0]
                for l in range(2,m): L[i,l]=al[k,l]*(u*L[i,l-1]-be[k,l]*L[i,l-2])
                for x in range(m):
                    z=0.
                    for y in range(m): z+=FT[k,x,y]*L[i,y]
                    LF[i,x]=z
                z=0.
                for x in range(m): z+=LF[i,x]*L[i,x]
                h+=z/(3*(N-2)); pw[i]*=S[i]
                if k==0:
                    z=0.
                    for x in range(m): z+=L[i,x]*one[x]
                    h+=2*z/(3*(N-2))
            for m_ in range(3):
                i,j,l=((0,1,2),(0,2,1),(1,2,0))[m_]; z=0.
                for x in range(m): z+=LF[i,x]*L[j,x]
                if k>1: q2=2*co[m_]*c1[m_]-c0[m_]; c0[m_]=c1[m_]; c1[m_]=q2
                t+=z*(1. if k==0 else c1[m_])/3
        if nf:
            G=np.empty(3); D=np.empty(3)
            for i in range(3):
                u=U[i]; D[i]=max(2-2*u,1e-300)**-1.5; p0=1.; p1=u; g=c[0]+(c[1]*u if nf>1 else 0.)
                for l in range(2,nf): p2=((2*l-1)*u*p1-(l-1)*p0)/l; p0=p1; p1=p2; g+=c[l]*p1
                G[i]=g; t+=2/(N-2)*(1-u*u)*D[i]*g
            for m in range(3): i,j,l=((0,1,2),(0,2,1),(1,2,0))[m]; t+=(U[l]-U[i]*U[j])*(G[j]*D[i]+G[i]*D[j])
        out[q]=1-(h+t)/r
    return out
class GEv:
    def __init__(s,md,x):
        d=s.d=md.d3; F=md.full(x) if hasattr(md,'full') else md.mats(x); s.FT=np.zeros((d+1,)*3); s.al=np.zeros((d+1,d+1)); s.be=np.zeros((d+1,d+1)); s.d0=np.ones(d+1)
        for k,f in enumerate(F):
            s.FT[k,:len(f),:len(f)]=f; s.d0[k]=np.sqrt(.5*np.prod([(2*m+1)/(2*m) for m in range(1,k+1)]))
            if k<d: s.al[k,1]=np.sqrt(2*k+3)
            for l in range(k+2,d+1): s.al[k,l-k]=np.sqrt((4*l*l-1)/(l*l-k*k)); s.be[k,l-k]=np.sqrt(((l-1)**2-k*k)/(4*(l-1)**2-1))
        nf=getattr(md,'nf',0); s.one=F[0]@md.one; s.a=x[:md.dL+1].copy(); s.N=float(md.N); s.c=x[md.dL+1:md.dL+1+nf].copy()
    def __call__(s,P): return go(np.ascontiguousarray(P),s.FT,s.one,s.a,s.al,s.be,s.d0,s.d,s.N,s.c)
