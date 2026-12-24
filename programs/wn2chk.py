"""library points against the reduced form: rebuild levels/flows/pumps, cost by my functions vs model objective"""
import sys; from wn2f import *; from wno import *
for T in map(int,sys.argv[1].split(',')):
    Pm,w,D=data(T); 
    for nme,z in readsol(Pm.name if hasattr(Pm,'name') else 'waterno2_%02d'%T).items():
        x=np.array(solx(Pm,z),float); ix={n:j for j,n in enumerate(Pm.vn)}; R,eq,cs,big=split(Pm); tot=0; out=[]; lev=None
        # balances: rows with 1800/720/1600
        bal={1800.:{},720.:{},1600.:{}}; 
        for k in range(Pm.m):
            J={j:float(c) for j,c in dict(Pm.J[k]).items() if c}
            for A in bal:
                if A in J.values() and -A in J.values(): t=len(bal[A]); bal[A][t]=(sum(v*x[j] for j,v in J.items() if v==3600.),sum(v*x[j] for j,v in J.items() if v==-3600.),[x[j] for j,v in J.items() if v==A][0],[x[j] for j,v in J.items() if v==-A][0])
        a=[bal[1800.][t][2] for t in range(T)]; b=[bal[720.][t][2] for t in range(T)]; c=[bal[1600.][t][2] for t in range(T)]; Q1=[bal[1800.][t][0]/3600 for t in range(T)]; Q2=[bal[720.][t][0]/3600 for t in range(T)]; Q3=[bal[1600.][t][0]/3600 for t in range(T)]
        for t in range(T):
            for k,Q,X in ((1,Q1[t],a[t]),(2,Q2[t],b[t]-a[t]),(3,Q3[t],c[t]-b[t])):
                if Q<1e-7: out.append('-'); continue
                val=[(lambda r:(float(r[0]),cfg) if r[1]<=1e-5 else (1e9,cfg))(P(k,cfg,Q,X,1e-5)) for cfg in CFG[k]]; m=min(val); tot+=w[t]*m[0]; out.append(''.join(map(str,m[1])))
        print(T,nme,'model %.6f reduced %.6f viol %.1e'%(objective(Pm,x),tot,violation(Pm,x)),'pumps',' '.join('/'.join(out[3*t:3*t+3]) for t in range(T))[:200])
    print('w',[round(v,3) for v in w],'hours order check levels',np.round(a[:3],3))
