"""chainN: x_{i+1}=x_i+b(u_i+u_{i+1}), x_0=1, x_N=3, sum c_i w_i=4, w_i=sqrt(1+u_i^2), c_0=c_N=b, else c=2b; minimise sum c_i w_i x_i.
With masses m_i=c_i w_i, interior cells give  sum m_i x_i = mu*B - sum c u_i sig_i (sig_i = mass midpoint), and for phi(s)=sqrt((s-s0)^2+H^2):
 c u_i (sig_i-s0)+cH <= m_i phi(sig_i) <= int_cell phi  (Cauchy; midpoint rule for convex phi).  Hence for every (s0,H):
 obj >= m_0 + 3 m_N + mu B - s0 (B-A) + H(1-2b) - int_0^mu phi,  A=1+p, B=3-q, p=b u_0, q=b u_N, m_0=sqrt(b^2+p^2), m_N=sqrt(b^2+q^2), mu=4-m_0-m_N.
The outer minimum over (p,q) is enclosed by subdivision with fixed (s0,H) per cell and gradient bounds."""
from ledger import *; from scipy.optimize import minimize
def parse(nm):
    P=read(nm); N=P.m-1; assert P.n==2*(N+1); f=None; b=None
    x0=[j for j in range(P.n) if P.lb[j]==P.ub[j]==1][0]; xN=[j for j in range(P.n) if P.lb[j]==P.ub[j]==3][0]; nxt={}
    for k in range(P.m):
        if P.con[k]!=('n','0') and P.con[k][0]!='n': L_=k; continue
        J=P.J[k]; a=[j for j in J if J[j]==-1][0]; d=[j for j in J if J[j]==1][0]; us=[j for j in J if j not in(a,d)]; assert len(us)==2 and J[us[0]]==J[us[1]] and P.cl[k]==P.cu[k]==0; b=b or -J[us[0]]; assert -J[us[0]]==b; nxt[a]=(d,set(us))
    ch=[x0]; U=[]
    while ch[-1] in nxt: d,u=nxt[ch[-1]]; ch.append(d); U.append(u)
    assert ch[-1]==xN and len(ch)==N+1; u=[(U[0]-U[1]).pop()]
    for s in U: u.append((s-{u[-1]}).pop())
    assert P.cl[L_]==P.cu[L_]==4 and P.sense=='min' and not any(P.g.values()) and not any(P.J[L_].values()); c=[b]+[2*b]*(N-1)+[b]; rng=np.random.default_rng(1)
    for _ in range(4):
        z=rng.normal(size=P.n)*2; w=[math.sqrt(1+z[j]**2) for j in u]
        assert abs(objective(P,z)-sum(ci*wi*z[j] for ci,wi,j in zip(c,w,ch)))<1e-9 and abs(activity(P,L_,z)-sum(ci*wi for ci,wi in zip(c,w)))<1e-9
    assert all(P.lb[j]<-1e300 and P.ub[j]>1e300 for j in range(P.n) if j not in (x0,xN)); return P,N,b,ch,u
I=lambda s,H:0.5*(s*np.sqrt(s*s+H*H)+H*H*np.arcsinh(s/H))
def val(p,q,s0,H,b):
    m0=np.sqrt(b*b+p*p);mN=np.sqrt(b*b+q*q);mu=4-m0-mN;A=1+p;B=3-q
    return m0+3*mN+mu*B-s0*(B-A)+H*(1-2*b)-(I(mu-s0,H)-I(-s0,H))
def best(p,q,b):
    """closed-form catenary: sqrt(mu^2-(B-A)^2)=2H sinh(h/2H), tanh m=(B-A)/mu, s0=H sinh(h/2H-m)"""
    m0=math.hypot(b,p);mN=math.hypot(b,q);mu=4-m0-mN;D=2-q-p;h=1-2*b
    R=math.sqrt(max(mu*mu-D*D,0))/h
    if R<=1+1e-9: H=50.; z=h/(2*H)
    else:
        z=math.sqrt(6*(R-1)) if R<2 else math.log(2*R*max(1,math.log(2*R)))
        for _ in range(60):
            f=math.sinh(z)/z-R; g=(z*math.cosh(z)-math.sinh(z))/z**2; dz=f/g; z=max(z-dz,z/2)
            if abs(dz)<1e-14*z: break
        H=h/(2*z)
    m=math.atanh(max(-1+1e-12,min(1-1e-12,D/mu))); s0=H*math.sinh(min(50,max(-50,z-m))); return s0,H,float(val(p,q,s0,H,b))
def solve(nm,tol):
    P,N,b,ch,u=parse(nm); L=4.; lbs=math.inf
    # domain: m0+mN<=4 and interior vertical span |B-A|<=mu; both p,q in [-4,4]
    def center(p,q): return best(p,q,b)
    r=minimize(lambda z:best(z[0],z[1],b)[2],[-b,b],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12)); pm=r.x; vm=r.fun; target=vm-tol
    st=[(-4.,4.,-4.,4.)]; cells=0; low=math.inf
    while st:
        p0,p1,q0,q1=st.pop(); cells+=1
        mp=0. if p0<=0<=p1 else min(abs(p0),abs(p1)); mq=0. if q0<=0<=q1 else min(abs(q0),abs(q1)); lo0,loN=math.hypot(b,mp),math.hypot(b,mq); muU=4-lo0-loN
        if muU<0: continue
        # |B-A|=|2-q-p|<=mu
        d0,d1=2-q1-p1,2-q0-p0; da=0. if d0<=0<=d1 else min(abs(d0),abs(d1))
        if da>muU: continue
        pc,qc=(p0+p1)/2,(q0+q1)/2; hp,hq=(p1-p0)/2,(q1-q0)/2; hi0,hiN=math.hypot(b,max(abs(p0),abs(p1))),math.hypot(b,max(abs(q0),abs(q1))); muL=max(4-hi0-hiN,0.)
        mc=4-math.hypot(b,pc)-math.hypot(b,qc)
        if mc>=abs(2-pc-qc)*1.0001+1e-9: s0,H,v=best(pc,qc,b)
        else: s0,H,v=(max(mc,.1)/2-(2-pc-qc)/2),1e-3,None
        # gradient of val in p: m0'(1-B+phi(mu-s0)) + s0,  in q: mN'(3-B+phi(mu-s0)) - mu + s0 ; phi monotone pieces -> enclose
        phi=lambda s:math.sqrt((s-s0)**2+H*H); ph=(min(phi(muL),phi(muU)) if not muL<=s0<=muU else H,max(phi(muL),phi(muU)))
        dm=lambda a,c:(a/math.hypot(b,a),c/math.hypot(b,c)); mul=lambda x,y:(min(x[0]*y[0],x[0]*y[1],x[1]*y[0],x[1]*y[1]),max(x[0]*y[0],x[0]*y[1],x[1]*y[0],x[1]*y[1]))
        B=(3-q1,3-q0); gp=mul(dm(p0,p1),(1-B[1]+ph[0],1-B[0]+ph[1])); gp=(gp[0]+s0,gp[1]+s0); gq=mul(dm(q0,q1),(3-B[1]+ph[0],3-B[0]+ph[1])); gq=(gq[0]-muU+s0,gq[1]-muL+s0)
        if mc<0: l=lo0+3*loN+muU*min(0.,min(1+p0,3-q1)-muU)-1e-12      # interior heights >= min(A,B)-mu
        else: l=val(pc,qc,s0,H,b)-hp*max(map(abs,gp))-hq*max(map(abs,gq))-1e-12
        if l>=target: low=min(low,l); continue
        if hp>=hq: st+=[(p0,pc,q0,q1),(pc,p1,q0,q1)]
        else: st+=[(p0,p1,q0,qc),(p0,p1,qc,q1)]
        if cells>4e5: raise RuntimeError('too many cells')
    x=min((np.array(solx(P,d)) for d in readsol(nm).values() if violation(P,solx(P,d))<1e-7),key=lambda z:objective(P,z))
    r=rec(nm,low,'rigorous','discrete catenary duality: Cauchy + midpoint rule for a convex potential; end cells by verified subdivision',x=x)
    print(nm,'N',N,'min over ends %.9f at'%vm,pm,'certified %.9f'%low,'cells',cells,'listed',r['listed_dual'],r['listed_primal'],'viol %.0e'%r['viol'],'gap %.2e'%r['relgap'],flush=True)
if __name__=='__main__': solve(sys.argv[1],float(sys.argv[2]))
