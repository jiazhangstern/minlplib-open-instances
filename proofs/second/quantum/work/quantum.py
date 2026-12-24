"""quantum: min over x2 in [1e-4,10], x3 in [1e-3,10] of A(b) x2^(1/x3) + B(b) x2^(-1/x3) + C(b) x2^(-2/x3), b=1/x3
A=.5 x3^2 Gamma(2-.5b)/Gamma(.5b), B=.5 Gamma(1.5b)/Gamma(.5b), C=Gamma(2.5b)/Gamma(.5b)"""
import mpmath as mp, sys, math, time
mp.mp.dps=60; mp.iv.dps=40; iv=mp.iv
def f(x2,x3): x2,x3=mp.mpf(x2),mp.mpf(x3); b=1/x3; g=mp.gamma; return (mp.mpf('.5')*x3**2*g(2-b/2)*x2**b+mp.mpf('.5')*g(1.5*b)*x2**-b+g(2.5*b)*x2**(-2*b))/g(b/2)
import re
sol=[l.split() for l in open('data/minlplib/x_sol/minlplib/sol/quantum.p1.sol') if len(l.split())==2]; print('listed point',sol,'value',mp.nstr(f(sol[1][1],sol[2][1]) if len(sol)==3 else f(sol[0][1],sol[1][1]),15))
print('A) approach to the pole x3 -> 0.25 from below, x2=10')
for e in (1e-2,1e-4,1e-8,1e-12,1e-15): print('  x3 = 0.25-%g'%e,mp.nstr(f(10,mp.mpf('.25')-mp.mpf(e)),8))
x3=0.25*(1-2**-53); print('  double just below 0.25:',repr(x3),mp.nstr(f(10.,x3),8)); 
import math
print('  in plain double arithmetic:',(.5*x3**2*math.gamma(2-.5/x3)*10**(1/x3)+.5*math.gamma(1.5/x3)*10**(-1/x3)+math.gamma(2.5/x3)*10**(-2/x3))/math.gamma(.5/x3))
