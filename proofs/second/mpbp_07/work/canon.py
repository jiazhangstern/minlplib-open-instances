"""shift the transfers of a stored point to earlier periods with the same rule as option sh of mpc.py, check the shifted point on the original model, print the counts before and after.  python canon.py NN [dims]"""
import sys; sys.path[:0]=['work','.']
from mpc import *; from show import read,solx,objective,violation
n=sys.argv[1]; dims=sys.argv[2:]; cm=CM('mpbp_'+n); D,P=cm.D,cm.P; d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/mpbp_%s.sol'%n) if len(l.split())>1}; best=d_['objvar'] if 'objvar' in d_ else None
AT={(a[1],a[2],a[3]):i for i,a in enumerate(cm.arcs)}; Z={(a[1],a[2],a[3]) for a in cm.arcs if d_.get(P.vn[a[4]],0)>.5}
cnt=lambda Z,d:len(Z) if d=='T' else sum((('S' if b in D.S else 'B' if e in cm.B else 'D')==d[0]) and (len(d)==1 or t<=int(d[2:])) for b,e,t in Z)
print('before',{d:cnt(Z,d) for d in dims}); moved=[]; ch=True
while ch:
    ch=False
    for (b,d,t) in sorted(Z,key=lambda q:q[2]):
        if b not in cm.B or t<1 or (b,d,t-1) not in AT or (b,d,t-1) in Z: continue
        i,k=AT[b,d,t],AT[b,d,t-1]
        if cm.arcs[k][6]<=0 or any(e==b and s==t-1 for _,e,s in Z): continue          # tank b is being filled in t-1
        if d in cm.B:
            if abs(cm.cap[d,t]-cm.cap[d,t-1])>1e-9 or any(q==d and s==t-1 for q,_,s in Z): continue      # receiving tank discharges in t-1
        else:
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; j1=[j for j in D.ext.get((d,t-1),[]) if P.ub[j]>0][0]
            if P.lb[j]>0 or P.g.get(j,0)!=P.g.get(j1,0) or P.ub[j1]<P.ub[j] or any(e==d and s==t-1 for _,e,s in Z): continue
        Z.remove((b,d,t)); Z.add((b,d,t-1)); moved.append((b,d,t,t-1)); ch=True; break
print('moved (from, to, period, new period)',moved); print('after ',{d:cnt(Z,d) for d in dims}); print('fix='+','.join('%s:%d:%d'%(d,cnt(Z,d),cnt(Z,d)) for d in dims))
m=lean(cm,1,True,10000)          # model WITHOUT the rule, all transfers fixed to the shifted schedule
for i in m.data['keep']: a=cm.arcs[i]; v=float((a[1],a[2],a[3]) in Z); m.chgVarLb(m.data['z'][i],v); m.chgVarUb(m.data['z'][i],v)
left=[q for q in Z if AT[q] not in m.data['keep']]; m.setParam('display/verblevel',0); m.setParam('limits/time',60); m.optimize(); print('shifted schedule: transfers outside the model',left,'| status',m.getStatus(),'value %.6f'%m.getPrimalbound(),'stored %.6f'%float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1]))
