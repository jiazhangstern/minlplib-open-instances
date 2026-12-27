"""bound.py : rigorous bound for super3t (interval arithmetic, mpmath.iv). See README.md for the steps."""
import sys,os; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'../densitymod')]
from nl import *; from mpmath import iv; iv.dps=30
P=read('super3t'); I={P.vn[j]:j for j in range(P.n)}; q=lambda s:iv.mpf(s); lb=lambda k:iv.mpf(repr(float(P.lb[I['x%d'%k]]))); ub=lambda k:iv.mpf(repr(float(P.ub[I['x%d'%k]])))
def box(a,b): return iv.mpf([a,b])
def lo(f,B,n):      # lower bound of f over the box B (list of intervals), n parts per side
    from itertools import product
    def cut(b): a,c=b.a,b.b; return [box((a+(c-a)*i/n).a,(a+(c-a)*(i+1)/n).b) for i in range(n)]
    return min((f(*z).a for z in product(*map(cut,B))),key=float)
hv=lambda T,p:q('-252.9344394')+18*(q('.001')*(-q('.77445911')*p**2+q('237.40770361')*p)+q('.1')*(q('2.07715474')*T-q('.11052164')*T*p)-q('.00108340443')*T**2-q('1.180274')*p/T)
hl=lambda T,p:q('-319.2957342')+18*(-q('.1353812')*T**2+q('.920571709')*T+q('.012044842403')*T**3+q('1.0589532e-5')*p**2+q('.00049891277')*p)
hO=lambda T:q('.032385')*T**2+q('2.9154')*T+q('1.84')/T-q('.000339')*T**3-q('9.589')
hN=lambda T:q('.052605')*T**2+q('2.4229')*T-q('1.8')/T-iv.mpf([q('.000771666666').a,q('.000771666667').b])*T**3-q('7.069')
hW=lambda T:q('.039205')*T**2+q('3.4376')*T+q('4.23')/T-q('253.871')
hC=lambda T:q('.02184')*T**2+q('5.1128')*T+q('14.69')/T-q('413.886')
Ts=lambda p:q('.426776')+q('38.927')/(q('9.48654')-iv.log(p))      # saturation temperature
# 1. all steam enthalpies that can go to the process: T <= 8.7 (870 K), p in [.005, 16] MPa
assert float(Ts(q(16)).b)+2<8.7 and all(float(P.ub[I['x%d'%k]])<=8.7 for k in (557,560)) and all(float(P.ub[I['x%d'%k]])<=2 for k in (561,564)) and all(float(P.ub[I['x%d'%k]])<=0 for k in (972,986,1000))
hm=-lo(lambda T,p:-hv(T,p),[box(q('2.83').a,q('8.7').b),box(q('.005').a,16)],200)
H=q('598.4325774')+hm*(2*q('.6173')+q('1.0802')); U=310+H
# 2. stack: T >= 2.83 (variable bound), air x537 <= 21 kmol/s
T=box(q('2.83').a,18); A=q('5.00653518892856'); HA=lo(lambda T:q('.2059')*hO(T)+q('.7748')*hN(T)+q('.019')*hW(T)+q('.0003')*hC(T)+A,[T],4000); HF=lo(lambda T:hC(T)+2*hW(T)-2*hO(T)+q('74.8772275008101')+q('802.361'),[T],4000)
LW=lo(lambda T,p:hW(T)-(q('-286.594647927535')+18*(q('1.0589532e-5')*p**2+q('.00049891277')*p)),[T,box(0,16)],40); assert LW>0
# 3. condenser: at least .5 kmol/s, vapour fraction at least .87
D=ub(1024)*0+lb(1024)*q('.87')*lo(lambda p:hv(Ts(p),p)-hl(Ts(p),p),[box(q('.005').a,q('.1').b)],400)
k=q('.98')-min(HF,iv.mpf(0),key=float)/q('802.361'); den=50+ub(537)*min(HA,iv.mpf(0),key=float)+D
r=k*U/(U+den); print('steam enthalpy <= %.4f, process heat <= %.4f MW, useful output <= %.4f MW'%(float(hm),float(H.b),float(U.b))); print('air part of the stack loss >= %.4f kJ/mol, fuel part >= %.4f, latent heat of injected water >= %.3f'%(float(HA),float(HF),float(LW)))
print('condenser duty >= %.4f MW'%float(D.a)); print('BOUND efficiency <= %.8f, objective >= %.8f'%(float(r.b),-float(r.b)))
# the inequality at the listed point
X=[solx(P,d) for d in readsol('super3t').values()]; x=min(X,key=lambda x:objective(P,x)); g=lambda k:x[I['x%d'%k]]; n=g(203)+g(555)+g(556); t=iv.mpf(g(84))
S=g(537)*float((q('.2059')*hO(t)+q('.7748')*hN(t)+q('.019')*hW(t)+q('.0003')*hC(t)+A).mid)+n*float((hC(t)+2*hW(t)-2*hO(t)+q('74.8772275008101')+q('802.361')).mid); d=7.87303533490899*g(1028)
print('listed point: objective %.9f violation %.1e; .98 Q - 50 - stack %.4f - condenser %.4f - useful output %.4f = %.1e MW'%(objective(P,x),violation(P,x),S,d,g(1056),.98*g(1055)-50-S-d-g(1056)))
assert g(1056)-g(1053)<=float(H.b) and d>=float(D.a)
