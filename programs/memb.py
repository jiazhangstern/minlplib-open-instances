"""4stufen/beuster: 4-stage membrane cascade.  Stage: inlet (M0,c0) -> outlet (M,c); permeate q=M0-M with conc cp=(M0 c0-M c)/q; wall conc 50cp; n modules (area n/20).
film: J=k ln(49cp/(c-cp)), k=a(7936.5 v)^.75; pressure p=J/65.38+pi(50cp)-pi(cp); power=1.5873(2.7778e-5 p M0+5.5556e-6 n 373.932 v), pumps>=power_circ/1.1"""
from show import *; import math
P=read('4stufen'); X=[solx(P,z) for z in readsol('4stufen').values()][0]
KA=65.38084; pi=lambda c:1e-5*(12.09*c*c+3.66*c-8e-2*c**3+2.592e-4*c**4)
def coefs():
    g=lambda k,j:float(P.J[k].get(j,0)); return dict(KA=-g(53,38),K46=-g(69,42),e87=-g(73,79),e91=-g(77,83),pump=-g(81,87),c53=-g(94,53),c54=-g(95,54),c0=-g(96,0),c51=-g(97,51),fix=float(P.cl[93]))
C=coefs(); CONST=3271.22725820856+C['fix']; LOSS=4.57380420143865
def stage(M0,c0,M,c,n):
    q=M0-M; cp=(M0*c0-M*c)/q; J=20*q/n; t=math.log(49*cp/(c-cp)); k=J*2.77777777777778e-7/t; v=(k/1.13572384718704e-8)**(4/3)/7936.50793650794
    p=J/C['KA']+pi(50*cp)-pi(cp); feed=2.77777777777778e-5*p*M0; circ=C['e87']*n*C['K46']*v; N=math.ceil(-1e-9+-0+circ*C['pump']*-1 if C['pump']<0 else circ*C['pump']-1e-9)
    return dict(q=q,cp=cp,J=J,t=t,v=v,p=p,feed=feed,circ=circ,N=N,cost=C['c53']*N+C['c54']*C['e91']*(feed+circ)+C['c0']*q+C['c51']*n/20+LOSS*q*cp)
if __name__=='__main__':
    print(C); tot=CONST; st=[(X[2],X[6])]+[(X[10+i],X[14+i]) for i in range(4)]
    for i in range(4):
        n=round(X[26+i]); r=stage(*st[i],*st[i+1],n); tot+=r['cost']; print(i,'M %.3f c %.4f -> M %.3f c %.4f n %d'%(*st[i],*st[i+1],n),{k:round(v,5) for k,v in r.items()},'model p %.5g v %.5g pumps %g circ %.5g'%(X[38+i],X[42+i],X[55+i],X[87+i]))
    print('rebuilt total',tot,'model',objective(P,X)); 
    print('bounds',[(j,P.lb[j],P.ub[j]) for j in (10,14,18,22,26,30,34,38,42,46,55,63,67,71,75,83,87,91)], [(j,P.lb[j],P.ub[j]) for j in (101,133,59)])
