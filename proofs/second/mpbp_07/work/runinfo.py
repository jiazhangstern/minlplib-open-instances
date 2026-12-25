"""prints everything needed to repeat a SCIP run: versions, seed, limits, tolerances, all parameters that differ from the defaults"""
def show(m,seed,tl,opt):
    import pyscipopt as ps, platform, sys, importlib.metadata as im
    d=ps.Model().getParams(); p=m.getParams(); print('RUN python %s, pyscipopt %s, SCIP %s, numpy %s, %s %s'%(platform.python_version(),im.version('pyscipopt'),m.version(),im.version('numpy'),platform.system(),platform.machine()))
    print('RUN random seed shift %s, time limit %s s, options %s, one thread'%(seed,tl,opt)); print('RUN tolerances '+', '.join('%s=%g'%(k,p[k]) for k in ('numerics/feastol','numerics/dualfeastol','numerics/epsilon','numerics/sumepsilon','limits/gap','limits/absgap')))
    print('RUN changed parameters '+', '.join('%s=%s'%(k,p[k]) for k in sorted(p) if p[k]!=d.get(k)),flush=True)
