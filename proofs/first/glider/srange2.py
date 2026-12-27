"""srange2.py: |s_n|^2 <= R^2 - 2 floor((n-1)/2) BETA,  R from srange.py (all n), BETA = smallest drag loss of |s|^2 per step (interval arithmetic).
 With F_k = A_k + (0,g) = r_k^2 (lift, drag): |F_k| = r_k^2 M, M = (L^2+D^2)^(1/2), D r^3 = |F|^(3/2) D/M^(3/2) >= KAPPA |F|^(3/2),  KAPPA = min over 0<=c<=1.4.
 s_k = u_k + A_k = u_{k+1} - A_{k+1}, u = (2/h) v  =>  F_k + F_{k+1} = (0,2g) + u_{k+1} - u_k.  If one of the two losses is >= 2 b (b = KAPPA (g-delta)^(3/2)) nothing is to be shown;
 otherwise r <= (2 KAPPA g^(3/2)/CD0)^(1/3) =: rb for both, delta = 2 rb/h, |F_k|+|F_{k+1}| >= 2 (g-delta), and by convexity the two losses together are >= 2 b.
 |s_n|^2 = |s_0|^2 - (8/h) sum_{k<=n} (g vy_k + D_k r_k^3); srange.py uses the loss of step n only, so the pairs of the first n-1 steps can be subtracted:  BETA = (8/h) b."""
from flint import arb,ctx; from srange import A,g,CD0,CD2,CL,box
def kappa(n=2000):
    b=None
    for i in range(n):
        c=box(1.4*i/n,1.4*(i+1)/n); D=CD0+CD2*c*c; L=CL*c; v=float((D/(L*L+D*D).sqrt().__pow__(A('1.5'))).lower()); b=v if b is None else min(b,v)
    return b
KAP=kappa()
def beta(ha,hb):
    k=A(KAP); rb=(2*k*g.__pow__(A('1.5'))/CD0).root(3); d=2*rb/A(ha); return float((8/A(hb)*k*(g-d).__pow__(A('1.5'))).lower())*(1-1e-12)
if __name__=='__main__':
    print('KAPPA >= %.6f'%KAP); [print('h in [%g, %g]: BETA >= %.6f'%(a,b,beta(a,b))) for a,b in ((381,400),(528,560),(600,620),(620,630),(630,641))]
    import numpy as np; rng=np.random.default_rng(1); from numpy import hypot,sqrt      # test with random steps: loss of |s|^2 in two steps
    cd0,cd2,cl,G=.0026894,.0055102642,.0791,9.81; w=1e9
    for h in (400.,620.):
        s=rng.uniform(-10,10,(200000,2)); L0=0
        for t in range(2):
            c=rng.uniform(0,1.4,len(s)); D=cd0+cd2*c*c; L=cl*c; R0,R1=s[:,0],s[:,1]-G; nr=hypot(R0,R1); lo=np.zeros(len(s)); hi=lo+3000.
            for _ in range(60): r=.5*(lo+hi); f=r*hypot(2/h+D*r,L*r)<nr; lo=np.where(f,r,lo); hi=np.where(f,hi,r)
            p=2/h+D*r; q=L*r; dt=p*p+q*q; v=np.c_[(p*R0-q*R1)/dt,(q*R0+p*R1)/dt]; L0=L0+8/h*D*r**3; s2=4/h*v-s; assert abs((s2**2).sum(1)-(s**2).sum(1)+8/h*(G*v[:,1]+D*r**3)).max()<1e-6; s=s2
        print('h %g: smallest loss of two random steps %.5f >= 2 BETA = %.5f'%(h,L0.min(),2*beta(h,h))); assert L0.min()>=2*beta(h,h)
