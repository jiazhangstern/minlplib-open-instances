"""record SCIP duals as cls='solver'. Skips instances that already hold a certified record at least as good; flags duals that cross the listed primal."""
import json,glob,os; from ledger import *
T=table().set_index('name'); new=[];cross=[];pc=[];keep=[]
for f in sorted(glob.glob('runs/scip/*.base.json')):
    r=json.load(open(f)); n=r['name']
    if 'dual' not in r: continue
    d=r['dual']; s=1 if T.objsense[n].strip()=='min' else -1; pb=T.primalbound[n]; db=T.dualbound[n]
    if r['nsol']>0 and (not np.isfinite(pb) or s*(pb-r['primal'])>1e-6*max(1,abs(pb))): pc.append((n,pb,r['primal']))
    if abs(d)>=1e19: continue
    if np.isfinite(pb) and s*(d-pb)>1e-6*max(1,abs(pb)): cross.append((n,pb,d,r['status'])); continue
    if np.isfinite(db) and s*(d-db)<=1e-6*max(1,abs(db)): continue
    g='results/'+n+'.json'
    if os.path.exists(g):
        q=json.load(open(g))
        if q['cls']!='solver':
            if s*(d-q['new_dual'])>1e-6*max(1,abs(d)): keep.append((n,q['cls'],q['new_dual'],d))
            continue
    a=rec(n,d,'solver','SCIP 10, %.0f s, status %s'%(r['time'],r['status'])); new.append((n,db,d,pb,a['closed']))
print('recorded',len(new),'closed by SCIP',[a[0] for a in new if a[4]]); 
for a in new: print('  ',*a)
print('SCIP better than a certified bound of mine (not recorded):',keep); print('dual crosses listed primal (suspicious, not recorded):',cross); print('candidate better primals (need own check):',pc)
