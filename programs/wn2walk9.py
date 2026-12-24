"""moves the three levels of hour 5 (matched by value) of the 9 h point to the better solution"""
from wn2 import *; from wno import *; from ipo import Loc
P=read('waterno2_09'); x=np.load('runs/w2/wn2pt_09.npy'); a=pickle.load(open('runs/w2/wn2pt9_in.pkl','rb'))[1]; b=pickle.load(open('runs/w2/wn2_09_final.pkl','rb'))[1]; A,B=np.array(a[2]),np.array(b[2]); mv={}
for l,co in ((0,1800.),(1,720.),(2,1600.)):
    for k in range(P.m):
        J={j:float(c) for j,c in dict(P.J[k]).items() if c}
        if co in J.values() and -co in J.values():
            for j,c in J.items():
                if abs(c)==co and abs(x[j]-B[5][l])<2e-4: mv[j]=(B[5][l],A[5][l])
print('moved variables',[(P.vn[j],np.round(v,4)) for j,v in mv.items()]); loc=Loc(P,1e-9,1500,30.); fx={j:float(round(x[j])) for j in P.int}
for s in (.1,.3,.5,.7,.85,1.):
    y=loc(x,fix={**{j:o+s*(n-o) for j,(o,n) in mv.items()},**fx}); print('step',s,'%.6f %.1e'%(y[1],y[2]))
    if y[2]<1e-6: x=y[0]
x0=x.copy(); best=None
for nm,keep in (('all held',list(mv)),('a held',[j for j,(o,n) in mv.items() if n==5. or abs(n-5)<1e-6]),('a and b held',[j for j,(o,n) in mv.items() if abs(n-5)<1e-6 or n<4])):
    for tol in (1e-9,1e-11):
        y=Loc(P,tol,2000,40.)(x0,fix={**{j:min(max(mv[j][1],P.lb[j]),P.ub[j]) for j in keep},**fx}); z=np.array(y[0],float)
        for j in P.int: z[j]=round(z[j])
        o,v=objective(P,z),violation(P,z); print(nm,tol,'%.6f %.1e'%(o,v))
        if v<=1e-8 and (best is None or o<best[0]): best=(o,v,z)
if best and best[0]<900.05: np.save('runs/w2/wn2pt_09_new.npy',best[2]); print('saved',best[:2])
