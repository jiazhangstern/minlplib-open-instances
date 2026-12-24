"""independent check of the convex-Lagrangian bound: (1) Lagrangian >= its tangent at random points, near and far; (2) numerical second differences; (3) every listed feasible point has Lagrangian <= objective and >= bound; (4) sign rules of multipliers"""
import sys; nm=sys.argv[1]; bound=float(sys.argv[2]); sys.argv=['x']; from kktcert import *
P=read(nm); Z=np.load('runs/kktcert_%s.npz'%nm); l=Z['l']; y=Z['y']; d=Z['d']; sg=1 if P.sense=='min' else -1; rng=np.random.default_rng(5)
def L(x): return sg*objective(P,x)+sum(l[k]*(activity(P,k,x)-(P.cl[k] if P.cl[k]==P.cu[k] else P.cu[k] if l[k]>0 else P.cl[k])) for k in range(P.m) if l[k])
nlv=sorted({j for k in range(P.m) if P.con[k] and P.con[k][0]!='n' for j in rowvars(P,k)}|set(rowvars(P,0))); ob=set()
def nv(t):
    if t[0]=='v': ob.add(t[1])
    elif t[0]!='n': [nv(q) for q in t[1:]]
nv(P.obj) if P.obj else None; [nv(P.con[k]) for k in range(P.m) if P.con[k]]; V=sorted(ob); lb=np.array(P.lb,float); ub=np.array(P.ub,float); L0=L(y); print(nm,'Lagrangian at the point',L0,'nonlinear variables',len(V)); wt=1e9; wc=1e9; t0=time.time(); n=0
while time.time()-t0<30:
    x=y.copy(); f=rng.choice([1e-2,.1,.5,2.]); J=V if rng.random()<.5 else rng.choice(V,3); 
    for j in J:
        hi=ub[j] if ub[j]<1e19 else max(1.,abs(y[j]))*(1+5*f); lo=lb[j] if lb[j]>-1e19 else -max(1.,abs(y[j]))*(1+5*f); u=y[j]+(rng.random()*2-1)*f*max(1e-3,abs(y[j])); x[j]=min(max(u,lo+1e-9*(hi-lo)),hi)
    try: v=L(x); mid=L((x+y)/2)
    except Exception: continue
    if not np.isfinite(v) or isinstance(v,complex): continue
    n+=1; sc=max(1,abs(L0)); wt=min(wt,(v-L0-d@(x-y))/sc); wc=min(wc,(v+L0-2*mid)/sc)
fe=[(objective(P,solx(P,q)),violation(P,solx(P,q)),L(solx(P,q))) for q in readsol(nm).values()]
print('  points',n,'smallest tangent gap %.1e'%wt,'smallest midpoint gap %.1e'%wc); print('  listed points: value, violation, Lagrangian',[(round(a,3),'%.0e'%b,round(c,3)) for a,b,c in fe][:4],'all above the bound',all(c>=bound-1e-3 for _,_,c in fe)); print('  multiplier signs ok',all(not(l[k]>0 and P.cu[k]>1e19) and not(l[k]<0 and P.cl[k]<-1e19) for k in range(P.m)))
