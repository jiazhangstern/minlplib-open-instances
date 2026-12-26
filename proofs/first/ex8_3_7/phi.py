"""Upper limit b <= phi(a) for every tank of every steady network fed with (6,0), rates a'=-(a^2+.6a), b'=g a^2-.6b-.1b^2.
phi: piecewise linear, phi(6)=0, on [a_i-h,a_i] slope -m_i with m_i = max(0, R(a_i,phi_i)), R(a,b)=(g a^2-.6b-.1b^2)/(a^2+.6a), and m_i<=m_(i-1).
Why valid: R grows with a and falls with b, so -phi' >= R(a,b) for all b>=phi(a) on the segment; phi is concave, so f(a,b)=b-phi(a) is convex. If the largest f over the tanks (the feed has f=0) were M>0 at tank y with active piece i,
then mix = y-(V/F) r(y) has f(mix) >= f_i(mix) = f(y)-(V/F)(b'-phi_i' a') and b'-phi_i' a' = (a^2+.6a)(R-m_i) < 0 (strict: m_i has a margin), so f(mix)>M unless V=0, but the mix is an average of tanks and feed: contradiction.
(V=0 only: the tank equals its mix, so M would pass on to its sources and at last to the feed; loops without feed are dropped, see README.)"""
import numpy as np
def table(g,N=6000):
    a=np.linspace(6,0,N+1); f=np.zeros(N+1); m=9.
    for i in range(N): R=(g*a[i]**2-.6*f[i]-.1*f[i]**2)/(a[i]**2+.6*a[i]); m=min(m,max(0.,R)+1e-9) if R>-1e-9 or m<1e-6 else min(m,1e-9); assert m>=max(R,0); f[i+1]=f[i]+m*(a[i]-a[i+1])
    return a[::-1].copy(),f[::-1].copy()*(1+1e-12)
if __name__=='__main__':
    for g,top in ((.5,2.),(1.,1.)):
        a,f=table(g); print('g',g,'phi at 5,4,3,2,1,0:',np.interp([5,4,3,2,1,0],a,f).round(5),'old limit',[min((6-x)/top,2.0834 if g<1 else 4.) for x in (5,4,3,2,1,0)],'concave',bool((np.diff(f,2)<=1e-12).all()))
        rng=np.random.default_rng(0); w=-9.; n=0
        for _ in range(4000):          # random networks, including long series (close to plug flow)
            nt=5; W=np.exp(rng.normal(size=(nt,nt))*3)*(rng.random((nt,nt))<.4); 
            if rng.random()<.5: W=np.diag(np.full(nt-1,1.),1)*1.
            f0=np.zeros(nt); f0[0]=1; f0+=(rng.random()<.5)*rng.random(nt); ex=.05+rng.random(nt)*(rng.random()<.5); s=W.sum(1)+ex; M=W/s[:,None]; F=np.linalg.solve(np.eye(nt)-M.T,f0); V=np.exp(rng.normal(size=nt)*1.2-2)*F; A=np.full(nt,3.); 
            for it in range(400): inn=(6*f0+M.T@(F*A)); t=V; A=2*inn/(F+.6*V+np.sqrt((F+.6*V)**2+4*V*inn))
            b=np.zeros(nt)
            for it in range(400): inn=M.T@(F*b)+V*g*A*A; b=2*inn/(F+.6*V+np.sqrt((F+.6*V)**2+.4*V*inn))
            if abs(6*f0+M.T@(F*A)-F*A-V*(A*A+.6*A)).max()<1e-9*max(1,F.max()): n+=1; w=max(w,(b-np.interp(A,a,f)).max())
        print('   random networks',n,'largest b - phi(a) %.2e'%w)
