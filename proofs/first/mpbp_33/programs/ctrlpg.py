"""control of the pattern method: with a target BELOW the best plan the cell of that plan must not be closed.  python work/ctrlpg.py NN CUT T S V SEED..."""
import sys; sys.path[:0]=['work','.']
from pgrid import *
n,cut,T,S,V,seeds=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),[float(v) for v in sys.argv[5].split(',')],[int(v) for v in sys.argv[6:]]
q=enum(n,V,cut,[[T,T],[S,S]],[],4,False); print('target',cut,'T',T,'S',S,'thresholds',V,'patterns',len(q['leaves']),'%.0fs'%q['t'],flush=True)
for s in seeds:
    for b,v in q['leaves']:
        r=leaf(n,V,cut,[[T,T],[S,S]],[[4,b]],False,90.,s,'ctl%d'%s); print(' seed',s,b,'linear bound',v,r['st'],r['obj'],r['ub'],'%.0fs'%r['t'],flush=True)
