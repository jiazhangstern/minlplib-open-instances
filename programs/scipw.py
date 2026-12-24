"""recheck of a closure that rests on SCIP: every nonlinear row is widened by delta*max(1,|side|), other seed (option noobbt); the bound of this larger model must still reach the closing value.
python scipw.py name delta seconds seed"""
import sys,json,time; from pyscipopt import Model; from common import NL
nm,dl,tl,sd=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); q=json.load(open('results/%s.json'%nm)); m=Model(); m.hideOutput(); t=time.time(); m.readProblem(NL+nm+'.nl'); n=e=0; inf=m.infinity()
for c in m.getConss():
    if c.getConshdlrName()!='nonlinear': continue
    a,b=m.getLhs(c),m.getRhs(c); n+=1; e+=a==b
    if a>-inf: m.chgLhs(c,a-dl*max(1.,abs(a)))
    if b<inf: m.chgRhs(c,b+dl*max(1.,abs(b)))
m.setParam('limits/time',tl); m.setParam('limits/memory',3000); m.setParam('limits/gap',2e-6); m.setParam('randomization/randomseedshift',sd); m.setParam('propagating/obbt/freq',-1) if 'noobbt' in sys.argv else None; m.optimize(); s=1 if q['sense']=='min' else -1; d,p,b=m.getDualbound(),m.getPrimalbound(),q['best_primal']; gap=s*(b-d)/min(abs(b),abs(d)) if min(abs(b),abs(d))>0 else 9
print(nm,'delta %.0e seed %d'%(dl,sd),'nonlinear rows',n,'equations',e,m.getStatus(),'bound %.8g'%d,'best of widened %.8g'%p,'recorded best %.8g'%b,'gap to recorded %.2e'%gap,'CONFIRMED' if gap<=1e-4 else 'not confirmed','nodes',m.getNTotalNodes(),'%.0fs'%(time.time()-t),flush=True)
