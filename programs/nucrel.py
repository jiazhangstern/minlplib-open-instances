"""how tight can the pattern-free relaxation be?  max k_T over K_1, p_t with the exact eigen equations, linear burn, d>=0, p<=2/n and the chain inequality
   sum_i delta_i d_iT >= (A^2/m + sum delta_i^2)/2, A=a(T-1), delta_i=a sum_{t<T} p_it, d=1.2-K   (from sum over chains of d_end^2 >= A^2/m).  Local solves only: this is an estimate, not a bound."""
from nucsol import *; import casadi as ca, time
def fresh(nm): return {'nuclear14a':6,'nuclear25a':5,'nuclear49a':7,'nuclear10b':13}[nm]
def build(nm,quad=True,steps=None):
    A,n,T,a=data(nm); a=abs(list(a)[0]); G=A['G']; m=fresh(nm); AA=a*(T-1); d1=ca.SX.sym('d',n); p=ca.SX.sym('p',n,T); k=ca.SX.sym('k',T); g=[];lb=[];ub=[]
    D=[d1]
    for t in range(T-1): D.append(D[-1]+a*p[:,t])
    for t in range(T):
        g.append((k[t]*p[:,t]-(1.2-D[t])*ca.mtimes(ca.DM(G),p[:,t]))*n); lb+= [0]*n; ub+=[0]*n; g.append(ca.sum1(p[:,t])); lb.append(1); ub.append(1)
    de=D[-1]-d1; g.append(ca.sum1(d1)); 
    # sum d_1 = sum over non-discharged d_T: the m largest d_T sum to A at least (they are the discharged ones: sum = A exactly), so sum d_1 = sum d_T - A holds automatically
    lb.append(0); ub.append(1e3)
    if quad: g.append(ca.dot(de,D[-1])-.5*(AA**2/m+ca.dot(de,de))); lb.append(0); ub.append(1e3)
    x=ca.vertcat(d1,ca.vec(p),k); S=ca.nlpsol('S','ipopt',{'x':x,'f':-k[T-1],'g':ca.vertcat(*g)},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.max_iter':600,'ipopt.tol':1e-8}); return A,n,T,a,G,m,S,np.array(lb,float),np.array(ub,float)
def run(nm,tries=8,quad=True,seed=0,lim=50):
    A,n,T,a,G,m,S,lb,ub=build(nm,quad); rng=np.random.default_rng(seed); best=None; t0=time.time(); vals=[]
    for it in range(tries):
        d=np.sort(rng.random(n))*.12; d[:m]=0; d=rng.permutation(d); P=[];ks=[]; dd=d.copy()
        for t in range(T):
            M=(1.2-dd)[:,None]*G; v=np.ones(n)
            for _ in range(400): v=M@v; v/=v.sum()
            ks.append((M@v).sum()); P.append(v); dd=dd+a*v
        x0=np.r_[d,np.concatenate(P),ks]; r=S(x0=x0,lbx=0,ubx=np.r_[np.full(n,1.2),np.full(n*T,2./n),np.full(T,1.3)],lbg=lb,ubg=ub); st=S.stats()['return_status']; f=-float(r['f']); ok=st in('Solve_Succeeded','Solved_To_Acceptable_Level'); vals.append((round(f,5),st[:12]))
        if ok and (best is None or f>best[0]): best=(f,np.array(r['x']).ravel())
        if time.time()-t0>lim: break
    print(nm,'chain inequality',quad,'best local value',best and best[0],vals,'%.0fs'%(time.time()-t0),flush=True); return best
if __name__=='__main__':
    for q in (True,False): b=run(sys.argv[1],6,q,0,25)
