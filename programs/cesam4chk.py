import sys; seed=int(sys.argv[1]); sys.argv=['cesam4.py']; from cesam4 import *; import casadi as cd
rng=np.random.default_rng(seed); x=cd.MX.sym('x',N); 
# true feasible points: minimise random linear functions + entropy over the true curves
g=cd.vertcat(cd.DM(AE)@x-cd.DM(bE),x[list(map(int,cv))]-cd.DM(cf)*cd.exp(x[list(map(int,ca))])); f0=cd.sum1(cd.vertcat(*[x[int(i)]*cd.log(x[int(i)]+1e-14)-float(c)*x[int(i)] for i,c in zip(wi,wc)])); pr=cd.MX.sym('p',N); S=cd.nlpsol('s','ipopt',{'x':x,'p':pr,'f':f0+cd.dot(pr,x),'g':g},{'ipopt.print_level':0,'print_time':0,'ipopt.tol':1e-11,'ipopt.constr_viol_tol':1e-11}); x0=np.array([X[j] for j in used]+[math.log(X[Y]) for Y in Ys]+[X[e]+math.log(X[Y]) for T,Y,c,e in cells]); pts=[]; F=lambda x:sum(x[i]*(math.log(x[i])-c) for i,c in zip(wi,wc) if x[i]>1e-300)
for t in range(40):
    p=np.zeros(N); 
    if t: p[wi]=rng.normal(size=nw)*rng.choice([.05,.3,1.5])
    r=S(x0=x0,p=p,lbx=L0,ubx=U0,lbg=0,ubg=0); z=np.array(r['x']).ravel()
    if np.abs(np.array(r['g'])).max()<1e-8: pts.append((F(z),z))
print('true points',len(pts),'best value %.9f'%min(p[0] for p in pts),'listed %.9f'%O); bad=0; n=0; mg=9; t0=time.time(); ninf=0
while time.time()-t0<50:
    v,z=pts[rng.integers(len(pts))]; l,u=L0.copy(),U0.copy()
    for i in ca: w=(U0[i]-L0[i])*rng.choice([1,.5,.2,.05,.01]); a=z[i]-w*rng.random(); l[i]=max(L0[i],a); u[i]=min(U0[i],a+w)
    r=node((l,u)); n+=1
    if r is None or r[0]=='inf?': bad+=1; ninf+=1; continue
    if ((z<r[3]-1e-7)|(z>r[4]+1e-7)).any(): bad+=1
    mg=min(mg,v-r[0]); bad+=r[0]>v+1e-8
print('boxes around true points',n,'bounds above a true value or point cut off',bad,'(infeasible claims',ninf,') smallest margin %.2e'%mg)
