"""pattern version: enumerate multisets for each host type, classify: impossible by proven rules / packable (explicit coordinates) / unknown; then assignment MILP over patterns"""
import sys,math,itertools; import numpy as np, numba as nb
A,B,C,D,E=0.599362,0.342553,0.85617,1.52426,1.93213
@nb.njit(cache=True)
def relax(R,r,x,it):
    n=len(r); best=1e9
    for k in range(it):
        st=.5; mx=0.; 
        for i in range(n):
            d=math.sqrt(x[i,0]**2+x[i,1]**2); o=d+r[i]-R
            if o>mx: mx=o
            if o>0: x[i,0]-=x[i,0]/d*o; x[i,1]-=x[i,1]/d*o
            for j in range(i):
                dx=x[i,0]-x[j,0]; dy=x[i,1]-x[j,1]; d=math.sqrt(dx*dx+dy*dy)+1e-12; o=r[i]+r[j]-d
                if o>mx: mx=o
                if o>0:
                    wi=r[j]/(r[i]+r[j]); wj=1-wi; x[i,0]+=dx/d*o*wi; x[i,1]+=dy/d*o*wi; x[j,0]-=dx/d*o*wj; x[j,1]-=dy/d*o*wj
        if mx<best: best=mx
        if mx<1e-12: break
    return best
def pack(R,rad,starts=300,it=3000,seed=0):
    rng=np.random.default_rng(seed); r=np.array(sorted(rad,reverse=True)); b=1e9; bx=None
    for _ in range(starts):
        t=rng.uniform(0,2*np.pi,len(r)); q=np.sqrt(rng.random(len(r)))*(R-r); x=np.c_[q*np.cos(t),q*np.sin(t)]; m=relax(R,r,x,it)
        m=max(max((np.hypot(*x[i])+r[i]-R for i in range(len(r))),default=0),max((r[i]+r[j]-np.hypot(*(x[i]-x[j])) for i in range(len(r)) for j in range(i)),default=0))
        if m<b: b=m; bx=x.copy()
        if b<1e-9: break
    return b,r,bx
if __name__=='__main__':
    from ringp import load
    P,X,g,n,r,own,sums,host,pre,other=(None,)*10
    RE,RD=1.751910,1.382550
    names='ABC'; rs=(A,B,C)
    for lab,R,lim in (('E',RE,(5,8,2)),('D',RD,(3,8,1))):
        print('host',lab,R)
        for c in range(lim[2]+1):
            for a in range(lim[0]+1):
                last=None
                for b in range(lim[1]+1):
                    rad=[C]*c+[A]*a+[B]*b
                    if not rad: continue
                    m,_,_=pack(R,rad,150 if b<6 else 60)
                    if m<1e-9: last=b
                    else: print('   C%d A%d: max B found %s ; next overlap %.2e'%(c,a,last,m)); break
                else: print('   C%d A%d: B>=%s'%(c,a,last))
                if last is None: break
