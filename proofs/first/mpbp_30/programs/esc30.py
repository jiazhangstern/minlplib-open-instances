"""general model (cls.buildc, any number of tank layers) with the escape variable of escape.py.  MC=1 python work/esc30.py NN SECONDS SEED SPEC cut=CUT BOX... [th=V] [root]
status Cutoff = nothing above CUT, Optimal = a relaxed plan above CUT (saved in runs/imp_NN_TAG.npz)"""
import sys,os,time; sys.path[:0]=['work','.']
from cls import *
from escape import escape
def model(cm,spec,extra=(),th=1e-5):
    m=buildc(cm,spec,th=th,extra=extra); m.const=0.; m.one=m.var(1,1,0.); return m
def setup(h,x,tl,seed,verbose=False,opts=()):
    for k,v in (('output_flag',verbose),('time_limit',tl),('random_seed',seed),('threads',1),('mip_rel_gap',0.),('mip_abs_gap',.01),('mip_allow_restart',False))+tuple(opts): h.setOptionValue(k,v)
    s=highspy.HighsSolution(); s.col_value=list(x); h.setSolution(s)
def plan(cm,m,x):
    n=len(cm.arcs); z=[0]*n; f=np.zeros(n)
    for i in m.z: z[i]=int(x[m.z[i]]>.5); f[i]=x[m.f[i]] if z[i] else 0.
    return f,z
def solve(cm,spec,cut,extra,tl,seed,tag,verbose=False,th=1e-5,opts=(),fixf=None,sched=None,est=None):
    t0=time.time(); m=model(cm,spec,extra,th)
    if fixf: fixf(m)
    e,x,_=escape(m,cut); h=m.model(); setup(h,x,tl,seed,verbose,opts)
    if est:           # (seconds, limit): from then on stop when the explored share of the solver's tree lets expect more than limit seconds in all; or a list of (seconds, share): stop when so much time has passed and the explored share is still smaller
        import re; sh=[0.]; tr=[]; slow=[0]; RATE=float(os.environ.get('RATE','0')); h.setOptionValue('output_flag',True); h.setOptionValue('log_to_console',False); pat=re.compile(r'^\s*[A-Z]?\s+\d+\s+\d+\s+\d+\s+([\d.]+)%')
    if sched or est:         # sched = list of (seconds, gap): stop when so much time has passed and the bound is still more than gap above the target
        def cb(k,ms,out,i,u):
            t=time.time()-t1
            if k==highspy.cb.HighsCallbackType.kCallbackLogging:
                q_=est and pat.match(ms)
                if q_:
                    sh[0]=float(q_.group(1))/100
                    if t>=200*(len(tr)+1):
                        tr.append([round(t),round(sh[0],3)])          # how the explored share grows (field tr)
                        if RATE and t>=1000 and len(tr)>4:          # at the rate of the last 800 seconds the rest would need more than RATE times the time that is left
                            d,ds=tr[-1][0]-tr[-5][0],tr[-1][1]-tr[-5][1]
                            if ds<=0 or (1-tr[-1][1])*d/ds>RATE*(tl-t): slow[0]=1
                return
            if sched and any(t>=a and out.mip_dual_bound-cut>b for a,b in sched) or est and (any(t>=a and sh[0]<b for a,b in est) if isinstance(est,list) else t>est[0] and t>sh[0]*est[1]): i.user_interrupt=True
            if est and slow[0]: i.user_interrupt=True
        t1=time.time(); h.setCallback(cb,None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
        if est: h.startCallback(highspy.cb.HighsCallbackType.kCallbackLogging)
    h.run(); q=h.getInfo(); st=h.modelStatusToString(h.getModelStatus()); x=np.array(h.getSolution().col_value); fn=None
    if len(x) and x[e]<.5: f,z=plan(cm,m,x); fn='runs/imp_%s_%s.npz'%(cm.P.name[5:],tag); np.savez(fn,f=f,z=z,v=q.objective_function_value)
    if st=='Optimal' and x[e]>.5: st='Cutoff' if q.mip_dual_bound<=cut+.02 else 'Unclear'
    return dict(st=st,obj=round(q.objective_function_value,4),ub=round(q.mip_dual_bound,4),nodes=int(q.mip_node_count),t=round(time.time()-t0,1),plan=fn,cols=len(m.c),rows=len(m.rl),**(dict(sh=sh[0],tr=tr) if est else {}))
if __name__=='__main__':
    n,tl,seed,spec=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; o=sys.argv[5:]; cm=CM('mpbp_'+n); g=lambda k,d:([v[len(k)+1:] for v in o if v[:len(k)+1]==k+'=']+[d])[0]
    r=solve(cm,spec,float(g('cut','')),[v for v in o if v.count(':')==2],tl,seed,g('tag','x%d'%os.getpid()),'v' in o,float(g('th','1e-5'))); print('RESULT',n,spec,' '.join(o),'seed',seed,r,flush=True)
