import mpmath as mp,sys; from nl import *; from scipy.optimize import minimize; mp.mp.dps=30
nm=sys.argv[1]; P=read(nm)
# numeric structure: A=x4(x0,x1,x2) from row e3, B=x5 from e4; cubic e2 in x3; pick roots by scanning
def roots(x):
    x=list(x); X=[*x,0.,0.,0.]; q=lambda k,v:activity(P,k,v); X[4]=0.; X[4]=-(q(1,X)-0.)/P.J[1][4]; X[5]=0.; X[5]=(P.cl[2]-q(2,X))/P.J[2][5]
    g=lambda z:q(0,[*X[:3],z,*X[4:]])-P.cl[0]; v=[g(z) for z in (0.,1.,-1.,2.)]; M=np.array([[1,z,z*z,z**3] for z in (0.,1.,-1.,2.)]); c=np.linalg.solve(M,v)[::-1]; r=np.roots(c); r=r[abs(r.imag)<1e-9].real; out=[]
    for z in r:
        for _ in range(5): d=np.polyval(np.polyder(c),z); z-=np.polyval(c,z)/d if d else 0
        if z>X[5]: 
            Y=[*X[:3],float(z),*X[4:]]
            try: out.append((objective(P,Y),Y))
            except Exception: pass
    return sorted(out,key=lambda t:t[0])
def f(u):
    if min(u)<1e-12 or sum(u)>1-1e-12: return 1e9
    r=roots([*u,1-sum(u)]); return r[0][0] if r else 1e9
for d in readsol(nm).values(): x=solx(P,d); print(nm,'listed',objective(P,x),'viol %.1e'%violation(P,x),np.round(x,8),'surface',f(x[:2]),'roots',len(roots(x[:3])))
rng=np.random.default_rng(0); B=[]
for _ in range(60):
    u=rng.dirichlet([1,1,1])[:2]; r=minimize(f,u,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-15,maxiter=400)); B.append((r.fun,*np.round(r.x,6)))
B.sort(); out=[]
for b in B:
    if not out or abs(b[0]-out[-1][0])>1e-9: out.append(b)
print('  distinct local minima',out[:6]); u=minimize(f,B[0][1:],method='Nelder-Mead',options=dict(xatol=1e-13,fatol=1e-18,maxiter=900)).x; r=roots([*u,1-sum(u)])[0]; print('  best',r[0],'viol %.1e'%violation(P,r[1]),r[1]); np.save('runs/ex85_%s.npy'%nm,r[1])
