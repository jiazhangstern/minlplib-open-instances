# recorded: transswitch2383wpp, transswitch2383wpr
cd .; .venv/bin/python - <<'E'
d='./'; s=open(d+'tsils.py').read()
a="x,f,g=build(P); S=ca.nlpsol('S','ipopt',dict(x=x,f=sc*f,g=g),"; assert a in s
s=s.replace(a,"x,f,g=build(P); AP=np.array(pickle.load(open('runs/op/ts2383_ang.pkl','rb'))); E0,F0=11544,13927; i=AP[:,0].tolist(); j=AP[:,1].tolist(); ei=x[[E0+a for a in i]]; ej=x[[E0+a for a in j]]; fi=x[[F0+a for a in i]]; fj=x[[F0+a for a in j]]; im=fi*ej-ei*fj; re=ei*ej+fi*fj; t=np.tan(.26-1e-6); g=ca.vertcat(g,im-t*re,-im-t*re); S=ca.nlpsol('S','ipopt',dict(x=x,f=sc*f,g=g),")
s=s.replace("lbg=cl,ubg=cu)","lbg=np.concatenate([cl,np.full(5772,-1e20)]),ubg=np.concatenate([cu,np.zeros(5772)]))").replace("_tsq%d.pkl","_tsang%d.pkl").replace("best=descend(cur,{});","best=descend(cur,{}); pickle.dump((best[0],best[2],best[1]),open('runs/op/%s_tsang%d.pkl'%(NM,SD),'wb'));")
s=s.replace("    def descend(","    print('start pred',len(cur[3]),flush=True)\n    def descend(")
open(d+'tsang.py','w').write(s)
E
grep -c "np.full(5772" tsang.py
nohup .venv/bin/python -W ignore tsang.py transswitch2383wpr 2700 3 runs/op/ts3a_best.pkl 3 > runs/op/tsang.log 2>&1 &
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first
import sys,pickle; from ledger import *
def go(n,f,how):
    o,x=pickle.load(open('runs/op/%s.pkl'%f,'rb'))[:2]; old=json.load(open(RES+n+'.json')); h=old['how'].split(' Feasible point:')[0].split(' Point:')[0]; r=rec(n,old['new_dual'],old['cls'],h+how,x=np.array(x)); print(n,r['new_primal'],r['viol'],'gap %.3g'%r['relgap'])
go('transswitch2383wpr','ts2383r_A',' Feasible point: lines switched off guided by multipliers of an elastic model until every limit held, then cost descent by line switching (ts3w.py, tscoste.py).')
go('transswitch2383wpp','ts2383p_feasible2',' Feasible point: as for wpr with the angle limits of this model added (ts3a.py), converted to polar voltages (topolar.py).')
go('transswitch2736spr','ts2736r_A',' Point: line switching guided by multipliers, each candidate solved by Ipopt (tscost.py).')
E
sed 's#\.pkl\x27 *$##' /dev/null; .venv/bin/python -W ignore topolar.py 2736 transswitch2736spr transswitch2736spp runs/op/ts2736r_A.pkl runs/op/ts2736p.pkl 2>&1 | grep -v ^first; sleep 45; cat runs/op/tsang.log | grep -v ^first | cut -c1-200; tail -2 runs/op/chpmas.log | cut -c1-200
