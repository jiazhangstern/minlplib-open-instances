"""quantum: global minimum on the branch x3>0.25 (b=1/x3 in [0.1,4)).  For fixed b the objective is A t+B/t+C/t^2 with t=x2^b>0, A,B,C>0.
Branch and bound in b: log A, log B, log C bounded by the mean value theorem with the digamma function (increasing on (0,inf))."""
import mpmath as mp, heapq, sys, time
mp.mp.dps=30; M=mp.mpf; psi=lambda x:mp.digamma(x); lg=mp.loggamma
def coef(b): return (mp.log(M(1)/2)-2*mp.log(b)+lg(2-b/2)-lg(b/2), mp.log(M(1)/2)+lg(M(3)/2*b)-lg(b/2), lg(M(5)/2*b)-lg(b/2))
def mint(A,B,C):
    t=mp.sqrt(B/A)+mp.cbrt(2*C/A)
    for _ in range(60):      # Newton on the convex derivative A t^3 - B t - 2C = 0, from the right
        g=A*t**3-B*t-2*C; d=g/(3*A*t*t-B); t-=d
        if abs(d)<M(10)**-26*t: break
    return A*t+B/t+C/t**2,t
def low(b1,b2):
    m=(b1+b2)/2; r=(b2-b1)/2; la,lb_,lc=coef(m)
    # derivative ranges from monotone digamma
    da=(-2/b1-psi(2-b1/2)/2-psi(b2/2)/2, -2/b2-psi(2-b2/2)/2-psi(b1/2)/2); db=(M(3)/2*psi(M(3)/2*b1)-psi(b2/2)/2, M(3)/2*psi(M(3)/2*b2)-psi(b1/2)/2); dc=(M(5)/2*psi(M(5)/2*b1)-psi(b2/2)/2, M(5)/2*psi(M(5)/2*b2)-psi(b1/2)/2)
    e1=coef(b1); e2=coef(b2); w=b2-b1; L=[max(e1[k]+min(0,d[0])*w,(e2[k]-max(0,d[1])*w) if k else -mp.inf) for k,d in enumerate((da,db,dc))]
    m_=[max(L[0],la-max(abs(da[0]),abs(da[1]))*r),max(L[1],lb_-max(abs(db[0]),abs(db[1]))*r),max(L[2],lc-max(abs(dc[0]),abs(dc[1]))*r)]
    return mint(*[mp.exp(t) for t in m_])[0]
if __name__=='__main__':
    t0=time.time(); best=min((mint(*[mp.exp(c) for c in coef(M(k)/200)])[0],k) for k in range(20,800)); b=M(best[1])/200; b=mp.findroot(lambda s:mp.diff(lambda z:mint(*[mp.exp(c) for c in coef(z)])[0],s),b); v,t=mint(*[mp.exp(c) for c in coef(b)]); x3=1/b; x2=t**x3; print('stationary point x3',mp.nstr(x3,16),'x2',mp.nstr(x2,16),'value',mp.nstr(v,16))
    target=v*(1-M('1e-5')); st=[(M('0.1'),M(4)-M(10)**-12)]; n=0; mn=M(10)
    while st:
        b1,b2=st.pop(); n+=1; l=low(b1,b2)
        if l<target:
            assert b2-b1>1e-9; m=(b1+b2)/2; st+=[(b1,m),(m,b2)]
        else: mn=min(mn,l)
    print('minimum over x3 in (0.25,10], all x2>0, is at least',mp.nstr(mn,12),'boxes',n,'%.0fs'%(time.time()-t0)); r=mp.mpf(1); 
    # the last sliver b in [4-1e-12,4): A>=... grows without bound, B and C bounded below
    A=mp.exp(coef(M(4)-M(10)**-12)[0]); print('at the pole side A=',mp.nstr(A,5),'min value there',mp.nstr(mint(A,mp.exp(coef(M(4)-M(10)**-12)[1]),mp.exp(coef(M(4)-M(10)**-12)[2]))[0],5))
    import random; random.seed(1)      # test of the box bound
    bad=0
    for _ in range(3000): a=random.uniform(.1,3.9); w=10**random.uniform(-4,-1); s=random.uniform(a,min(a+w,3.99)); bad+= mint(*[mp.exp(c) for c in coef(M(s))])[0]<low(M(a),M(min(a+w,3.99)))-M(10)**-20
    print('box-bound tests violated:',bad,'of 3000')
