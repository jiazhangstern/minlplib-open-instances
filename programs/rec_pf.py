import glob; from ledger import *
def recinf(name,margin,how):
    global T
    import ledger; T=table().set_index('name')
    json.dump(dict(name=name,sense=T.objsense[name].strip(),listed_dual=None if not np.isfinite(T.dualbound[name]) else float(T.dualbound[name]),listed_primal=None,new_dual=math.inf,infeasible=True,margin=float(margin),cls='numeric-cert',how=how,optimal=True),open(RES+name+'.json','w'),indent=1)
best={}
for f in glob.glob('runs/pf2_*.json'):
    d=json.load(open(f)); n=d['name']
    if d['infeasible']: 
        if d['bound']>0: best[n]=('inf',d['bound'],d['mode'])
    elif n not in best or best[n][0]!='inf' and d['bound']>best[n][1]: best[n]=('ok',d['bound'],d['mode'])
for f in glob.glob('runs/tsbb_*.json'):
    d=json.load(open(f)); n=d['name']
    if d['bound']>best.get(n,('',-1e99))[1]: best[n]=('ok',d['bound'],d['mode']+' + branching on switches')
for n,(k,b,m) in sorted(best.items()):
    if k=='inf': recinf(n,b,m.upper()+' relaxation infeasible; Farkas multipliers re-evaluated independently'); print(n,'INFEASIBLE',b)
    else: r=rec(n,b,'numeric',m.upper()+' relaxation; bound re-evaluated from multipliers, valid for any multipliers'); print(n,r['listed_dual'],'->',r['new_dual'],r['best_primal'],r['relgap'],r['improved_dual'])
