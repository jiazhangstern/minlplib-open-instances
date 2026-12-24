"""proof that every box holding ellipsoids a (largest) and b without overlap has volume > T.
E={x: |A^-1 x|<=1} rotated by R: half width along unit v is |A R^T v|. n=normal of a separating plane, |n|>=0 with n1 largest (reflections and relabelling of the box axes).
Necessary: L>=2h1 and n.(L-h1) >= s1(n)+G(n), G(n)=min over orientations of b of s2(n)+n.h2. Rotations: q=(1,x,y,z)/|.|, x,y,z in [-1,1] (half-turns about the ellipsoid axes leave it unchanged).
On a cell every direction moves by at most an angle d; |Av|^2 along a great circle from v0 is >= min over t<=d of cos^2 q00-2 sin cos |P A^2 v0| + sin^2 amin^2."""
import numpy as np, sys, time, math
from numba import njit, prange, set_num_threads
@njit
def low(a,v0,v1,v2,d):
    x0=a[0]*a[0]*v0; x1=a[1]*a[1]*v1; x2=a[2]*a[2]*v2; q=x0*v0+x1*v1+x2*v2; g=math.sqrt(max(x0*x0+x1*x1+x2*x2-q*q,0.)); m=a[0]*a[0]; A=(q-m)/2; c=(q+m)/2
    if A<0: A=0.
    ph=min(2*d,math.pi-math.atan2(g,A)) if (A>0 or g>0) else 2*d
    return math.sqrt(max(c+A*math.cos(ph)-g*math.sin(ph),m))-1e-12
@njit
def rotm(x,y,z,R):
    s=1/(1+x*x+y*y+z*z); R[0,0]=1-2*s*(y*y+z*z); R[0,1]=2*s*(x*y-z); R[0,2]=2*s*(x*z+y); R[1,0]=2*s*(x*y+z); R[1,1]=1-2*s*(x*x+z*z); R[1,2]=2*s*(y*z-x); R[2,0]=2*s*(x*z-y); R[2,1]=2*s*(y*z+x); R[2,2]=1-2*s*(x*x+y*y)
@njit
def ang(x,y,z,e):   # rotation angle between the centre and any point of the cell
    f=1.
    for c in (x,y,z):
        t=max(abs(c)-e,0.); f+=t*t
    return 2*math.sqrt(3.)*e/math.sqrt(f)*(1+1e-12)
@njit
def ncell(y,z,w):   # centre, lower, upper of n on the cell, angle radius
    yl=max(y-w,0.); yu=min(y+w,1.); zl=max(z-w,0.); zu=min(z+w,1.); s=1/math.sqrt(1+y*y+z*z); n0=np.array([s,y*s,z*s]); lo=np.array([1/math.sqrt(1+yu*yu+zu*zu),yl/math.sqrt(1+yl*yl+zu*zu),zl/math.sqrt(1+yu*yu+zl*zl)])-1e-13; up=np.array([1/math.sqrt(1+yl*yl+zl*zl),yu/math.sqrt(1+yu*yu+zl*zl),zu/math.sqrt(1+yl*yl+zu*zu)])+1e-13; d=0.
    for a in (yl,yu):
        for b in (zl,zu): t=1/math.sqrt(1+a*a+b*b); c=min(1.,(1+a*y+b*z)*s*t); d=max(d,math.acos(c))
    return n0,lo,up,d+1e-12
@njit
def bnd(a,n0,nw,x,y,z,e,dn,R,h):    # lower bounds of the half widths and of s(n) on the cell
    rotm(x,y,z,R); d=ang(x,y,z,e)
    for k in range(3): h[k]=low(a,R[k,0],R[k,1],R[k,2],d)
    return low(a,n0[0]*R[0,0]+n0[1]*R[1,0]+n0[2]*R[2,0],n0[0]*R[0,1]+n0[1]*R[1,1]+n0[2]*R[2,1],n0[0]*R[0,2]+n0[1]*R[1,2]+n0[2]*R[2,2],d+dn)
@njit
def G(b,y,z,w,tol):    # lower bound of min_R s2(n)+n.h2 on the n cell
    n0,lo,up,dn=ncell(y,z,w); R=np.zeros((3,3)); h=np.zeros(3); best=1e9; st=np.zeros((200000,4)); sb=np.zeros(200000); N=1; st[0,3]=1.; lb=1e9
    st[0,:3]=0.; sb[0]=0.
    while N>0:
        N-=1; x0,y0,z0,e0=st[N]; 
        if sb[N]>=best-tol: lb=min(lb,sb[N]); continue
        e=e0/2
        for i in range(8):
            x=x0+(e if i&1 else -e); yy=y0+(e if i&2 else -e); zz=z0+(e if i&4 else -e); s=bnd(b,n0,lo,x,yy,zz,e,dn,R,h); v=s+lo[0]*h[0]+lo[1]*h[1]+lo[2]*h[2]
            c=bnd(b,n0,lo,x,yy,zz,0.,dn,R,h); u=c+lo[0]*h[0]+lo[1]*h[1]+lo[2]*h[2]
            if u<best: best=u
            if v>=best-tol: lb=min(lb,v)
            elif N<199990 and e>1e-4: st[N,0]=x; st[N,1]=yy; st[N,2]=zz; st[N,3]=e; sb[N]=v; N+=1
            else: lb=min(lb,v)
    return lb
@njit
def V(s,g,h,up):
    p=8*h[0]*h[1]*h[2]; d=s+g-(up[0]*h[0]+up[1]*h[1]+up[2]*h[2])
    if d<=0: return p
    r=1e18
    for k in range(3): r=min(r,p*(1+d/(2*h[k]*up[k])) if up[k]>0 else 1e18)
    return r
@njit
def cell(a,b,y,z,w,T,emin,tol):   # 1 if every configuration on the n cell needs volume > T
    if z-w>=y+w: return 1,0,0.      # n2>=n3 without loss of generality
    n0,lo,up,dn=ncell(y,z,w); g=G(b,y,z,w,tol); R=np.zeros((3,3)); h=np.zeros(3); st=np.zeros((100000,4)); N=1; st[0,3]=1.; cnt=0
    while N>0:
        N-=1; x0,y0,z0,e0=st[N]; e=e0/2
        for i in range(8):
            x=x0+(e if i&1 else -e); yy=y0+(e if i&2 else -e); zz=z0+(e if i&4 else -e); s=bnd(a,n0,lo,x,yy,zz,e,dn,R,h); cnt+=1
            if V(s,g,h,up)>T: continue
            if e<emin or N>99990: return 0,cnt,g
            st[N,0]=x; st[N,1]=yy; st[N,2]=zz; st[N,3]=e; N+=1
    return 1,cnt,g
@njit(parallel=True)
def level(a,b,Y,Z,w,T,emin,tol):
    r=np.zeros(len(Y),np.int64); c=np.zeros(len(Y),np.int64)
    for i in prange(len(Y)): q=cell(a,b,Y[i],Z[i],w,T,emin,tol); r[i]=q[0]; c[i]=q[1]
    return r,c
if __name__=='__main__':
    T=float(sys.argv[1]); set_num_threads(int(sys.argv[2])); ML=int(sys.argv[3]) if len(sys.argv)>3 else 9; a=np.array([1.,1.5,2.]); b=np.array([.7,1.,1.5]); t0=time.time(); K=16; w=.5/K; g=(np.arange(K)+.5)/K; Y,Z=[q.ravel() for q in np.meshgrid(g,g,indexing='ij')]; tot=0
    for L in range(ML):
        r,c=level(a,b,Y,Z,w,T,w/2,w/4); tot+=c.sum(); o=np.nonzero(r==0)[0]; print('level',L,'cells',len(Y),'left',len(o),'evaluations %.3g'%tot,'%.0fs'%(time.time()-t0),flush=True)
        if not len(o): print('PROVED volume >',T); break
        w/=2; Y=np.concatenate([Y[o]+s*w for s in (-1,1) for t in (-1,1)]); Z=np.concatenate([Z[o]+t*w for s in (-1,1) for t in (-1,1)])
    else: k=o[:5]; print('NOT proved; left around n2/n1,n3/n1',[(round(Y[i],4),round(Z[i],4)) for i in range(min(5,len(Y)))])
