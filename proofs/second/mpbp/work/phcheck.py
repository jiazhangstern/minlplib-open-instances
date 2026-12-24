"""full model against reduced model on random restrictions: optimal values must agree.  python phcheck.py NN SEED TRIALS"""
import sys; sys.path[:0]=['work','.']
from ph import *
n,seed,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng(seed); nm='mpbp_'+n; d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/'+nm+'.sol')}
for tr in range(K):
    c1=CM(nm); c2=CM(nm); zb={i:round(d_.get(c1.P.vn[a[4]],0.)) for i,a in enumerate(c1.arcs)}; m1=lean(c1,seed,True,10000); m2,q=phase(c2,seed+1,tail=True); Ts=q['Ts']; E=[i for i in m1.data['keep'] if c1.arcs[i][3]<=Ts]; assert set(E)==set(m2.data['keep']); t0=int(rng.integers(0,Ts-3)); w=int(rng.integers(3,5)); free={i for i in E if t0<=c1.arcs[i][3]<t0+w}; flip=rng.choice([i for i in E if i in free and zb[i]],1)
    out=[]
    for m in (m1,m2):
        for i in E:
            if i not in free: m.chgVarLb(m.data['z'][i],zb[i]); m.chgVarUb(m.data['z'][i],zb[i])
            elif i in flip: m.chgVarUb(m.data['z'][i],0)      # forbid one of the transfers used, so the optimum changes
        m.setHeuristics(ps.SCIP_PARAMSETTING.OFF) if tr%2 else None; m.setParam('limits/time',100); m.setParam('display/verblevel',0); m.optimize(); out.append((m.getStatus(),m.getPrimalbound() if m.getNSols() else None,m.getDualbound()))
    print(n,'trial',seed,tr,'window',t0,w,'full',out[0],'reduced',out[1],'AGREE' if out[0][0]==out[1][0] and (out[0][1] is None or abs(out[0][1]-out[1][1])<1e-3) else 'DIFFERENT or unfinished',flush=True)
