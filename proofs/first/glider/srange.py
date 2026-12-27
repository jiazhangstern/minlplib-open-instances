"""state range: |s_n|^2 = |s_0|^2 - (8/h) sum_{k=1..n} (g vy_k + D_k r_k^3)   (exact for the trapezoidal rule, no updraft for k>=1)
 y_n = y_0 + h (vy_0/2 + sum_{k<n} vy_k + vy_n/2) >= 0   =>   -sum_{k<=n} vy_k <= y_0/h + vy_0/2 - vy_n/2
 |s_n|^2 <= |s_0|^2 + (8g/h)(1000/h + vy_0/2) + (8/h) max_r (g r/2 - CD0 r^3)         interval arithmetic over h and c_0"""
from flint import arb,ctx; ctx.prec=80
A=arb; g=A('9.81'); CD0,CD2,CL=A('.0026894'),A('.0055102642'),A('.0791'); u0=A('2.5')*(1-A('6.25'))*(-A('6.25')).exp(); vx,vy=A('13.23'),A('-1.288'); w=vy-u0; r=(vx*vx+w*w).sqrt()
def box(a,b): return A(a).union(A(b))
def s0sq(c,h): D=CD0+CD2*c*c; L=CL*c; sx=2/h*vx-r*(L*w+D*vx); sy=2/h*vy+r*(L*vx-D*w)-g; return sx*sx+sy*sy
rm=(g/(6*CD0)).sqrt(); M=g*rm/3
import sys
def top(ha,hb,n=400):
    h=box(ha,hb); e=8*g/h*(1000/h+vy/2)+8/h*M; best=None
    for i in range(n):
        c=box(1.4*i/n,1.4*(i+1)/n); v=s0sq(c,h)+e; u=float(v.upper())
        best=u if best is None else max(best,u)
    return best**.5
if __name__=='__main__':
    for a,b in ((320,330),(350,360),(380,390),(390,400),(400,420),(420,440),(450,470),(500,520),(515,535),(535,555),(600,610),(620,626),(700,720),(860,885)): print(a,b,'every |s_n| <= %.4f'%top(a,b))
    print('|s_0| at c0=0 and 1.4, h=400:',float(s0sq(A(0),A(400)).sqrt()),float(s0sq(A('1.4'),A(400)).sqrt()))
