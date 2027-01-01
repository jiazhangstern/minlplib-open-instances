"""bound of fixed plans without / with the rows of tri.py.  python work/fixtri.py NN FILES"""
import sys,os,time; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
from cls import *
import tri
from ctree import LEV
def fv(cm,z,sp,mode,cut=None,sec=60):
    m=buildc(cm,sp,th=1e-5); on={i for i in range(len(z)) if z[i]>.5}
    if mode: tri.add(m,cm,mode==2)
    for i in m.keep: m.l[m.z[i]]=m.u[m.z[i]]=float(i in on)
    h=m.model(); [h.setOptionValue(k,v) for k,v in (('output_flag',False),('threads',1),('time_limit',sec),('mip_rel_gap',1e-6))]; t=time.time(); h.run(); s=h.modelStatusToString(h.getModelStatus()); return (round(h.getInfo().mip_dual_bound,2) if s!='Infeasible' else 'infeasible'),round(time.time()-t,1)
if __name__=='__main__':
    n=sys.argv[1]; cm=CM('mpbp_'+n)
    for fn in sys.argv[2:]:
        z=np.load(fn)['z']
        for l,sp in enumerate(LEV.split('#')[:2]): print(fn.split('/')[-1],'level',l,{('old','tri','tri+mc')[k]:fv(cm,z,'/'.join(sp.split('|')),k) for k in (0,1,2)},flush=True)
