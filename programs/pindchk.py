"""checks for pindyck: interval Hessian against finite differences, curvature-inflation claim on random segments, starting ranges, other local searches"""
import pickle,sys; sys.argv=['x','0']; from pind import *; import pindfin; from pindob import start; from scipy.optimize import minimize
import mpmath as mp_
rng=np.random.default_rng(2); bd=pickle.load(open('runs/pind_bd.pkl','rb')); lo,hi=bd['p']; b0=start(); print('least reserve possible from the first ranges %.1f (floor used: 50)'%b0['r'][0].min())
def sim(p):
    td,s,cs,r=TD0,S0,CS0,R0; o=[]
    for t in range(T):
        td=.87*td-.13*p[t]+dem[t]; a=cs+.75*s; b=1.1+.1*p[t]; y=a+b
        for _ in range(60): y=y-(y-a-b*np.exp(-LN*y))/(1+b*LN*np.exp(-LN*y))
        s=.75*s+b*np.exp(-LN*y); cs=y; d=td-s; r-=d; o.append((td,s,cs,d,r))
    return np.array(o)
bad=n=0; mg=9
for q in range(60):
    c=lo+(hi-lo)*rng.random(T) if q%2 else np.clip(p0+rng.normal(size=T)*6,lo,hi); w=(hi-lo)*10**rng.uniform(-3,-.5); a,b=np.maximum(lo,c-w),np.minimum(hi,c+w); p=a+(b-a)*rng.random(T); st=sim(p)
    if (st[:,0]<0).any() or (st[:,3]<0).any(): continue
    r=model(a,b)
    if r is None: bad+=1; continue
    J=r[0]; h=3e-2; e=np.eye(T)*h; F0=f(p); bad+=not(J.l-1e-6<=F0<=J.h+1e-6); g=np.array([(f(p+e[i])-f(p-e[i]))/(2*h) for i in range(T)]); bad+=((g<J.gl-1e-4)|(g>J.gh+1e-4)).any()
    ij=[(i,i) for i in range(T)]+[tuple(rng.integers(0,T,2)) for _ in range(20)]
    for i,j in ij: H=(f(p+e[i]+e[j])-f(p+e[i]-e[j])-f(p-e[i]+e[j])+f(p-e[i]-e[j]))/(4*h*h); bad+=not(J.Hl[i,j]-2e-5<=H<=J.Hh[i,j]+2e-5); n+=1
print('boxes with interval enclosure tested, Hessian entries',n,'violations',bad)
# profitable-ish random paths and local maxima from random starts
best=-9e9
for q in range(12):
    s=minimize(lambda p:-f(p) if (sim(p)[:,4]>1).all() else 1e6,np.clip(p0+rng.normal(size=T)*25,1,60),method='L-BFGS-B',bounds=[(0,150)]*T); best=max(best,-s.fun)
print('best profit from 12 other starts %.6f, listed %.6f'%(best,BEST))
# states of paths close to the listed profit stay in the proven ranges
out_=0;m=0
for q in range(4000):
    p=p0+rng.normal(size=T)*10**rng.uniform(-2,1)
    if (p<0).any(): continue
    s=sim(p)
    if (s[:,3]<0).any() or f(p)<BEST-1e-3: continue
    m+=1; out_+=any(((s[:,i]<bd[k][0]-1e-6)|(s[:,i]>bd[k][1]+1e-6)).any() for i,k in enumerate(('td','s','cs','d','r'))) or ((p<lo)|(p>hi)).any()
print('paths within 1e-3 of the listed profit',m,'outside the proven ranges',out_)
