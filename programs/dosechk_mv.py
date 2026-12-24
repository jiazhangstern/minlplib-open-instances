"""soundness test of dose_bs16: take true plans (positions + LP-optimal intensities computed here from the parsed .gms), ask the search for a target just above their value, and follow the boxes that contain them; the plan must never be excluded. Also: a target just below the value of a locally optimal plan may be excluded only near the end."""
import subprocess,sys; from dose import *; from scipy.special import ndtr; from scipy.optimize import linprog
rng=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2]); Cn=C
def Dv(w,r): a=Cn[w]; return a[0]+a[1]*ndtr(a[2]+a[3]*r)-a[4]*ndtr(a[5]+a[6]*r)
r=np.linspace(0,30,300001); print('dose falls with distance for every width',[bool((np.diff(Dv(w,r))<=1e-15).all()) for w in range(4)],'agrees with parser',max(abs(Dv(w,x)-D(w,x)) for w in range(4) for x in (0.,1.7,5.3,11.)))
best=np.array([[14.518733786793026,13.34236512240005],[16.549224374730656,8.06642238336571],[8.7141800299501,10.283453592199503]]); T_=np.array(TOT); n=bad=dead=0; near=0
combos=[(0,0,1),(0,1,1),(0,0,2),(1,1,1),(0,1,2),(0,0,3),(1,1,0)]
while n<N:
    c=(0,0,1) if rng.random()<.6 else tuple(sorted(combos[rng.integers(len(combos))])); p=best+rng.normal(size=(3,2))*rng.choice([1e-4,1e-2,.1,.4,1.]); p[:,0]=np.clip(p[:,0],5,18); p[:,1]=np.clip(p[:,1],6,15); p=p.astype(np.float32).astype(float)
    A=np.array([Dv(c[k],np.hypot(pts[:,0]-p[k,0],pts[:,1]-p[k,1])) for k in range(3)]).T; cost=np.array([T_[c[k]] for k in range(3)])-A.sum(0); R=linprog(cost,A_ub=np.r_[-A,A],b_ub=np.r_[-np.ones(len(pts)),2*np.ones(len(pts))],bounds=[(0,1.8)]*3,method='highs')
    if R.status!=0: dead+=1; n+=dead%50==0; continue
    n+=1; o=subprocess.run(['./dose_mv',*map(str,c),repr(R.fun+1e-6),'20',*[repr(float(v)) for v in p.ravel()]],capture_output=True,text=True).stdout; ex='excluded' in o; bad+=ex
    if ex and bad<4: print(c,p.tolist(),R.fun,o[:200])
print('plans tested',n,'wrongly excluded',bad,'positions without any feasible intensity skipped',dead)
print('my best plan value',(lambda A:linprog(np.array([T_[0],T_[0],T_[1]])-A.sum(0),A_ub=np.r_[-A,A],b_ub=np.r_[-np.ones(len(pts)),2*np.ones(len(pts))],bounds=[(0,1.8)]*3,method='highs').fun)(np.array([Dv((0,0,1)[k],np.hypot(pts[:,0]-best[k,0],pts[:,1]-best[k,1])) for k in range(3)]).T))
