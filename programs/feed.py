"""feedtray: for a fixed feed tray f the column has 3 inputs (D distillate, e=xD top purity, r reflux) and one closure equation.
Mole fractions sum to 1 on every tray (summing the component rows with the flow rows forces it), so each tray is a set of functions of its vapour fraction y.
Going down from the top: (e-x)hV(y)-(e-y)hL(x)-Q(y-x)=0 gives y of the tray below; same form below the feed with e=w (bottoms) and Q=-(D q+99.94)/B.  This script tabulates the per-tray functions from the model rows and writes feed_tab.h"""
from wno import *; import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import brentq
P=read('feedtray'); X=np.array(min([solx(P,z) for z in readsol('feedtray').values()],key=lambda x:objective(P,x)))
def val(t,v):
    o=t[0]
    if o=='n': return float(t[1])
    if o=='v': return v[t[1]]
    a=[val(b,v) for b in t[1:]]
    return sum(a) if o=='+' else a[0]-a[1] if o=='-' else -a[0] if o=='neg' else np.prod(a) if o=='*' else a[0]/a[1] if o=='/' else a[0]**a[1] if o=='^' else np.exp(a[0]) if o=='exp' else np.log(a[0]) if o=='log' else 1/0
N=9; pr=[float(next(c for c in P.J[2*n].values() if c)) for n in range(N)]
def K(n,i,T): return -val(P.con[2*n+i],{53+n:T,2*n:1.,2*n+1:1.})/pr[n]          # y_i = K_i(T) x_i on tray n (0-based)
def hL(n,T,x): return -val(P.con[37+n],{53+n:T,2*n:x,2*n+1:1-x})
def hV(n,T,y): return -val(P.con[46+n],{53+n:T,18+2*n:y,19+2*n:1-y})
def Tdew(n,y): return brentq(lambda T:y/K(n,0,T)+(1-y)/K(n,1,T)-1,300,430,xtol=1e-13,rtol=1e-15)
def Tbub(n,x): return brentq(lambda T:x*K(n,0,T)+(1-x)*K(n,1,T)-1,300,430,xtol=1e-13,rtol=1e-15)
A,B=-0.04,1.04; DEG=60
def fit(f):
    z=np.cos(np.pi*(np.arange(DEG+1)+.5)/(DEG+1)); v=np.array([f(A+(B-A)*(1+t)/2) for t in z]); c=C.chebfit(z,v,DEG); t=np.linspace(-1,1,333); err=max(abs(C.chebval(t,c)-np.array([f(A+(B-A)*(1+q)/2) for q in t]))); return c,err
if __name__=='__main__':
    tabs=[];E=[]
    for n in range(8):
        for f in (lambda y:y/K(n,0,Tdew(n,y)), lambda y:hV(n,Tdew(n,y),y), lambda y:(lambda T:hL(n,T,y/K(n,0,T)))(Tdew(n,y))):
            c,e=fit(f); tabs.append(c); E.append(e)
    c,e=fit(lambda x:hL(8,Tbub(8,x),x)); tabs.append(c); E.append(e); print('fit error max %.1e'%max(E),'T at y=0,1:',Tdew(0,0.),Tdew(7,1.))
    NC=128; M2=[]
    for c in tabs:
        d2=C.chebder(c,2); t=np.linspace(-1,1,NC*40+1); v=abs(C.chebval(t,d2))*(2/(B-A))**2; M2.append([1.02*v[i*40:(i+1)*40+1].max()+1e-9 for i in range(NC)])
    arr=lambda M:'{'+','.join('{'+','.join(repr(float(x)) for x in r)+'}' for r in M)+'}'
    d1=[np.r_[C.chebder(c),0]*(2/(B-A)) for c in tabs]
    open('feed_tab.h','w').write('#define DEG %d\n#define NC %d\n#define YA %r\n#define YB %r\n#define FERR %r\n#define HFM %r\n#define ZF 0.7\nstatic const double T0_[25][DEG+1]=%s;\nstatic const double T1_[25][DEG+1]=%s;\nstatic const double M2_[25][NC]=%s;\n'%(DEG,NC,A,B,float(2*max(E)+1e-13),-float(P.J[55][P.vn.index('x63')]),arr(tabs),arr(d1),arr(M2)))
    # closure at the listed point with plain floats
    v=dict(zip(P.vn,X)); D,e,r=v['x71'],X[16],v['x70']; w=(70-D*e)/(100-D); f=[v['b%d'%k] for k in range(91,98)].index(1)+1; print('listed: D %.6f xD %.6f r %.6f feed tray index %d w %.6f (model %.6f) sums %s'%(D,e,r,f,w,X[0],np.ptp([X[2*n]+X[2*n+1] for n in range(9)])))
    def closure(D,e,r,f):
        w=(70-D*e)/(100-D); q=(1+r)*hV(7,Tdew(7,e),e)-r*hL(8,Tbub(8,e),e); y=e; ys=[y]
        for n in range(6,-1,-1):       # from tray n+1 to tray n (0-based); feed tray f: trays below it use the bottom envelope
            T=Tdew(n+1,y); x=y/K(n+1,0,T); h=hL(n+1,T,x); E_,Q=(e,q) if n>=f else (w,-(D*q+100*float(P.J[55][P.vn.index('x63')]))/(100-D)); G=lambda y:(E_-x)*hV(n,Tdew(n,y),y)-(E_-y)*h-Q*(y-x); y=brentq(G,-.03,1.03,xtol=1e-14); ys.append(y)
        return y/K(0,0,Tdew(0,y))-w,ys
    c,ys=closure(D,e,r,f); print('closure at the listed point %.2e'%c,'largest vapour mismatch %.1e'%max(abs(ys[7-n]-X[18+2*n]) for n in range(8)))
    for dr in (-.02,-.005,.005,.02): print('  r%+.3f closure %.4f'%(dr,closure(D,e,r+dr,f)[0]))
