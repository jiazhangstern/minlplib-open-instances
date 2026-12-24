# active only with WIDEN set: every nonlinear row gets slack WIDEN*max(1,|side|) and another random seed just before SCIP solves
import os
if os.environ.get('WIDEN'):
    import pyscipopt; _M=pyscipopt.Model; _w=float(os.environ['WIDEN']); _s=int(os.environ.get('SEEDADD','17'))
    class Model(_M):
        def optimize(s):
            inf=s.infinity(); n=0
            for c in s.getConss():
                if c.getConshdlrName()!='nonlinear': continue
                a,b=s.getLhs(c),s.getRhs(c); n+=1
                if a>-inf: s.chgLhs(c,a-_w*max(1.,abs(a)))
                if b<inf: s.chgRhs(c,b+_w*max(1.,abs(b)))
            s.setParam('randomization/randomseedshift',s.getParam('randomization/randomseedshift')+_s)
            if os.environ.get('WLOG'): print('widened',n,'rows',flush=True)
            _M.optimize(s)
    pyscipopt.Model=Model
