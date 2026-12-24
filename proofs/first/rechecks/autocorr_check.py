import re,random,glob,os,casadi as ca
NL='data/minlplib/x_nl/minlplib/nl/'   # run from programs/
def energy(s,R):
    N=len(s); return sum(sum(s[j]*s[j+d] for j in range(i,i+R-d))**2 for i in range(N-R+1) for d in range(1,R))
random.seed(1); same=[]; other=[]
for f in sorted(glob.glob(NL+'autocorr_bern*.nl')):
    n=os.path.basename(f)[:-3]; m=re.match(r'autocorr_bern(\d+)-(\d+)',n); N,R=int(m[1]),int(m[2]); b=ca.NlpBuilder(); b.import_nl(f); x=ca.vertcat(*b.x); G=ca.Function('G',[x],[ca.vertcat(*b.g)]); lo,hi=b.x_lb,b.x_ub
    ob=[i for i in range(len(lo)) if lo[i]==-ca.inf or lo[i]<-1e20]; assert len(ob)==1 and x.shape[0]==N+1; ob=ob[0]; bi=[i for i in range(N+1) if i!=ob]
    e=[0.]*(N+1); g0=float(G(e)); e[ob]=1.; c=float(G(e))-g0; rhs=b.g_ub[0] if b.g_lb[0]<-1e20 else b.g_lb[0]; assert abs(rhs)<1e20 and abs(c)>0; D=[]
    for t in range(60):
        z=[random.randint(0,1) for _ in range(N)]; v=[0.]*(N+1)
        for i,q in zip(bi,z): v[i]=float(q)
        obj=(rhs-float(G(v)))/c; D.append(round(obj-energy([2*q-1 for q in z],R),6))
    (same if max(D)==min(D) else other).append((n[13:],min(D),max(D)))
print('agree up to a constant',len(same),[a for a,_,_ in same]); print('differ',len(other)); [print('  ',a,'difference between %g and %g'%(p,q)) for a,p,q in other]
