"""smallh.py N TARGET HTOP : proof (ball arithmetic) that x_N < TARGET for every step 0 < h <= HTOP.   Every bound below is exact for the trapezoidal rule.
 With s_k=(2/h)v_k+A_k, s'_k=(2/h)v_k-A_k (A_k acceleration) the rule for v is s'_{k+1}=s_k, so  |s_k|^2-|s'_k|^2=(8/h) A_k.v_k  adds up to
   sum_{k=1..N-1} A_k.v_k = (h/8)(|s'_N|^2-|s_0|^2).    A.v = -g vy - D r^3 + u F_y,  r: speed relative to the air, u: updraft (|u|<=2.5), |F_y|<=r^2 sqrt(D^2+L^2)
 y_N-y_0=-100 = h(vy_0/2+sum vy_k+vy_N/2), vy_0=vy_N=-1.288;  x_N = h(vx_0/2+sum vx_k+vx_N/2) <= h(13.23+sum r_k).
   sum (D_k r_k^3 - u_k F_y,k) <= B(h) = g(100/h-1.288) + (h/8)(|s_0|^2-|s'_N|^2)
 (a) h<=H1: with the updraft in every step: r <= nu (D r^3 - 2.5 r^2 sqrt(D^2+L^2)) + M(nu), so sum r <= nu B + (N-1) M(nu).     h(nu B) is bounded for h -> 0 because h B -> 100 g.
 (b) h>=H1=160: x_k>=x_1>=h*13.23/2>1000 for k>=1 (vx>=0), so |u_k|<=2.5(1+z^2)exp(-z^2), z>=7.5, below 1e-20; the gain u F_y is then below 1e-12 as long as r<1e3, and for r>=1e3 the drag is larger. sum r <= ((N-1)^2 B/CD0)^(1/3)."""
import sys; from flint import arb,ctx; ctx.prec=80
N=int(sys.argv[1]); TG=arb(sys.argv[2]); HT=float(sys.argv[3]); A=arb; g=A('9.81'); CD0,CD2,CL=A('.0026894'),A('.0055102642'),A('.0791'); VX,VY=A('13.23'),A('-1.288')
box=lambda a,b:A(a).union(A(b))
def cd(c): return CD0+CD2*c*c,CL*c
def sq0(h,sign,u,n=60):        # |(2/h)v +- A|^2 at an end of the trajectory: list of enclosures over c
    out=[]; w=VY-u; r=(VX*VX+w*w).sqrt()
    for i in range(n):
        D,L=cd(box(1.4*i/n,1.4*(i+1)/n)); ax=-r*(L*w+D*VX); ay=r*(L*VX-D*w)-g; out.append((2/h*VX+sign*ax)**2+(2/h*VY+sign*ay)**2)
    return out
U0=A('2.5')*(1-A('6.25'))*(-A('6.25')).exp()
def B(h,hU=False):      # u at x_N: any value in [-.4,2.5] for (a), zero (+-1e-20) for (b)
    s0=max(float(v.upper()) for v in sq0(h,1,U0)); sN=0. if hU else min(float(v.lower()) for v in sq0(h,-1,A(0)))
    return g*(100/h-A('1.288'))+h/8*(A(s0)-A(max(0,sN)))+A('1e-9')
def Mnu(nu,rt=200.,nr=2000,nc=100):   # max over r,c of r-nu(D r^3-2.5 r^2 sqrt(D^2+L^2));  beyond rt the function is negative and falling
    m=0
    for j in range(nc):
        D,L=cd(box(1.4*j/nc,1.4*(j+1)/nc)); q=(D*D+L*L).sqrt()*A('2.5'); assert D*rt>q and float((rt-nu*(D*rt-q)*rt*rt).upper())<0
        for i in range(nr): r=box(rt*i/nr,rt*(i+1)/nr); v=r-nu*r*r*(D*r-q); m=max(m,float(v.upper()))
    return m
worst=0; H1=160.
nu=.045; M=A(Mnu(A(nu))); k=0
# (a): h B(h) <= 100 g + (h^2/8)|s_0|^2 with (h^2/8)|s_0|^2 = |v_0 + h A_0/2|^2/2, bounded for 0<h<=H1
for i in range(320):
    h=box(H1*i/320,H1*(i+1)/320); w=VY-U0; r=(VX*VX+w*w).sqrt(); q=0
    for j in range(60):
        D,L=cd(box(1.4*j/60,1.4*(j+1)/60)); ax=-r*(L*w+D*VX); ay=r*(L*VX-D*w)-g; q=max(q,float((((VX+h*ax/2)**2+(VY+h*ay/2)**2)/2).upper()))
    x=h*(A('13.23')+(N-1)*M)+nu*(100*g+A(q)); worst=max(worst,float(x.upper()))
print('(a) 0<h<=%g: x_N <= %.0f'%(H1,worst),'M(nu) %.3f'%float(M)); assert worst<float(TG.lower())
h0=H1; w2=0
while h0<HT:
    h1=min(HT,h0+.5); h=box(h0,h1); b=B(h); assert float(b.lower())>0; x=h*(A('13.23')+(((N-1)**2*b/CD0).log()/3).exp()); u=float(x.upper()); w2=max(w2,u); ok=u<float(TG.lower())
    if not ok: print('stops at',h0,h1,u); break
    h0=h1
print('(b) %g<=h<=%g: x_N <= %.0f'%(H1,h0,w2),'target',sys.argv[2],'PROVED' if h0>=HT else 'NOT PROVED')
