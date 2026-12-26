"""control of a relaxation: true points of the original model must be feasible in it with the same value.
python work/check_relax.py NN SPEC NPOINTS SEED [sh]    points: the stored one and random ones reached from it by random neighbourhood steps that accept worse points (each checked with violation() on the original model)
with sh, the point is first shifted by the earliest-schedule rule"""
import sys; sys.path[:0]=['work','.']
from lns_hi import *
def shift(cm,f,z):
    D,P=cm.D,cm.P; AT={(a[1],a[2],a[3]):i for i,a in enumerate(cm.arcs)}; f=np.array(f,float); z=list(z); ch=True
    while ch:
        ch=False; Z={(a[1],a[2],a[3]) for i,a in enumerate(cm.arcs) if z[i]}
        for (b,d,t) in sorted(Z,key=lambda q:q[2]):
            if b not in cm.B or t<1 or (b,d,t-1) not in AT or (b,d,t-1) in Z: continue
            i,k=AT[b,d,t],AT[b,d,t-1]
            if cm.arcs[k][6]<=0 or any(e==b and s==t-1 for _,e,s in Z): continue
            if d in cm.B:
                if abs(cm.cap[d,t]-cm.cap[d,t-1])>1e-9 or any(q==d and s==t-1 for q,_,s in Z): continue
            else:
                j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; j1=[j for j in D.ext.get((d,t-1),[]) if P.ub[j]>0][0]
                if P.lb[j]>0 or P.g.get(j,0)!=P.g.get(j1,0) or P.ub[j1]<P.ub[j] or any(e==d and s==t-1 for _,e,s in Z): continue
            f[k]=f[i]; f[i]=0.; z[k]=1; z[i]=0; ch=True; break
    return f,z
def inrelax(cm,spec,f,z,sh):
    m=buildc(cm,spec,False,sh); out=[i for i in range(len(z)) if z[i] and i not in m.keep]
    if out: return 'arcs not in the model %r'%out,None
    for i in m.keep: m.l[m.z[i]]=m.u[m.z[i]]=float(z[i]); m.l[m.f[i]]=max(0.,f[i]-1e-5) if z[i] else 0.; m.u[m.f[i]]=f[i]+1e-5 if z[i] else 0.
    h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.run(); return h.modelStatusToString(h.getModelStatus()),h.getInfo().objective_function_value
if __name__=='__main__':
    n,spec,N,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); sh='sh' in sys.argv; cm=CM('mpbp_'+n); f,z=loadsol(cm,'work/sol/mpbp_%s.sol'%n); rng=np.random.default_rng(seed); Q=quals(cm); bad=0; k=0; t0=time.time(); vs=[]
    while k<N and time.time()-t0<float(os.environ.get('SEC','45')):
        x,_,_=cm.recover(f,z); v0,vi=float(objective(cm.P,x)),float(violation(cm.P,x))
        if vi<1e-7:
            f2,z2=shift(cm,f,z) if sh else (f,z); x2,_,_=cm.recover(f2,z2); assert violation(cm.P,x2)<1e-7,(violation(cm.P,x2)); st,v=inrelax(cm,spec,f2,z2,sh); ok=st=='Optimal' and abs(v-v0)<.05; bad+=not ok; k+=1; vs.append(v0)
            if not ok: print('NOT CONTAINED',st,v,v0,flush=True)
        for _ in range(8):
            kind,free=nbh(cm,z,rng,.22); C=levels(cm,f,z,Q,rng,2); pass
            # random objective: forbid a few of the present transfers to force a different schedule
            on=[i for i in range(len(z)) if z[i] and i in free]; no=set(rng.choice(on,min(len(on),1+int(rng.random()<.5)),replace=False).tolist()); zz=[0 if i in no else z[i] for i in range(len(z))]
            try: st,v,f1,z1=solve(cm,Q,C,zz,free-no,vs[0]*.85,3.,int(rng.integers(1,10**6)),allow=allowed(cm,f,z,Q,C,rng,3))
            except KeyError: continue       # a supply without any transfer
            if v is not None:
                p=polish(cm,f1,z1)
                if p: x=p[2]; f=np.array([x[a[0]] for a in cm.arcs]); z=[round(x[a[4]]) for a in cm.arcs]; break
    print('mpbp_'+n,'spec',repr(spec),'sh' if sh else '','true points tested',k,'different values',len({round(v,3) for v in vs}),'range %.1f to %.1f'%(min(vs),max(vs)),'not contained',bad,flush=True)
