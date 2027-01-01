"""value of given plans (transfers fixed) in the relaxation for several threshold sets.  MC=1 python work/fix30.py NN 'SPEC|SPEC..' FILES"""
import sys; sys.path[:0]=['work','.']
from cls import *
def fixval(cm,z,sp,th=1e-5,sec=60,cut=None):
    m=buildc(cm,sp,th=th); on={i for i in range(len(z)) if z[i]>.5}
    if on-set(m.keep): return 'arc not in the model'
    for i in m.keep: m.l[m.z[i]]=m.u[m.z[i]]=float(i in on)
    h=m.model(); 
    for k,v in (('output_flag',False),('threads',1),('time_limit',sec),('mip_rel_gap',1e-6)): h.setOptionValue(k,v)
    h.run(); s=h.modelStatusToString(h.getModelStatus()); q=h.getInfo(); return round(q.mip_dual_bound if s!='Infeasible' else -1,2) if s in('Optimal','Infeasible') else 'limit <= %.2f'%q.mip_dual_bound
if __name__=='__main__':
    n=sys.argv[1]; cm=CM('mpbp_'+n)
    for fn in sys.argv[3:]:
        z=np.load(fn)['z']; print(fn.split('_')[-2:],[fixval(cm,z,s) for s in sys.argv[2].split('|')],flush=True)
