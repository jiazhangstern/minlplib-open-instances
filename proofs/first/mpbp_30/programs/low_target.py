"""control: the closed part that contains a known true plan of value v is solved again as in the series (the first solve of function job of work/ctree.py), without the exclusions handed down, with a target just below v: must NOT be closed.
python work/low_target.py STATE TOP.json INDEX BELOW SEED      (TOP.json from own_where.py with TOPOUT=TOP.json; environment as in run_tree.sh: . ./tree_env.sh)"""
import sys,json,os; sys.path[:0]=['work','.']
import ctree as X, esc30
fn,top,i,below,seed=sys.argv[1],json.load(open(sys.argv[2])),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); L=[json.loads(l) for l in open(fn)]; h=L[0]; v,p,vv,rel,ub,obj=top[i]
c=[r for r in L[1:] if r['p']==p and r['st'] in X.CL][-1]; full='F' if not c.get('dropq') else ''; cut=round(v-below,4); old=esc30.solve
def solve(*a,**w):
    r=old(*a,**w); done=r['st']=='Infeasible' or r['st']=='Cutoff' and r['ub']<=cut+.02
    print('HARD plan',round(v,4),'target',cut,'->',r['st'],'value found' if r['plan'] else 'no plan',r['obj'],'bound',r['ub'],'CLOSED (wrong)' if done else 'NOT closed (right)','time',r['t'],'| in the series: target',c['obj'],c['st'],c['ub'],'time',c['t'],'answers',len(p.split()),flush=True); os._exit(0)
esc30.solve=solve
if __name__=='__main__': X.job('30',cut,c['T'],p,full+vv,h['order'],h['levels'],60.,60.,'',seed,'hard49_%d'%seed)
