"""relax2 with adjustable solver settings and cost scale (same model, same output); bounds are still recomputed by check2"""
import inspect,pf2; from pf2 import *
_s=inspect.getsource(pf2.relax2).replace('def relax2(','def relax3(').replace('fix={}):','fix={},OPT={},OS=1.):',1).replace("s.time_limit=tl","s.time_limit=tl; [setattr(s,a,b) for a,b in OPT.items()]")
_s=_s.replace("osc=max(1.,np.abs(c).max()/10) if not feas else 1.","osc=(max(1.,np.abs(c).max()/10) if not feas else 1.)*OS"); assert 'OPT.items' in _s and '*OS' in _s
exec(_s)
