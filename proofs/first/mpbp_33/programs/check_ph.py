"""control of the end-stage model (ph) of cases 33/34: true points, fixed up to the last supply period, must be feasible in it with at least their value.
[MC=1] QMARGIN=0 SEC=50 python work/check_ph.py NN SPEC NPOINTS SEED [FILES.npz]   points: the stored one, those reached by changing one to three transfers at random and computing the best flows (nlpph), each checked with violation()"""
import sys; sys.path[:0]=['work','.']
from nlpph import *
from check_relax import shift
def inph(cm,spec,f,z,Ts):
    if spec[:5]=='lean:': import lean; m=lean.build(cm,[float(v) for v in spec[5:].split(',') if v!='mc'],'mc' in spec)      # lean:V1,V2,..[,mc]
    else: m=buildc(cm,spec,False,True,ph=True,th=1e-3)
    out=[i for i in range(len(z)) if z[i] and cm.arcs[i][3]<=Ts and i not in m.keep]
    if out: return 'arcs not in the model %r'%out,None
    for i in m.keep: m.l[m.z[i]]=m.u[m.z[i]]=float(z[i]); m.l[m.f[i]]=max(0.,f[i]-1e-5) if z[i] else 0.; m.u[m.f[i]]=f[i]+1e-5 if z[i] else 0.
    h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('mip_rel_gap',0.); h.setOptionValue('mip_abs_gap',1e-6); h.run(); return h.modelStatusToString(h.getModelStatus()),h.getInfo().objective_function_value
if __name__=='__main__':
    n,specs,N,seed=sys.argv[1],sys.argv[2].split('|'),int(sys.argv[3]),int(sys.argv[4]); cm=CM('mpbp_'+n); f,z=loadsol(cm,'work/sol/mpbp_%s.sol'%n); rng=np.random.default_rng(seed); Ts=max(t for s in cm.S for t in range(cm.T) if cm.D.sup[s,t]>0); t0=time.time(); vs=[]; bad=0; dif=[]
    def test(f,z):
        global bad
        x,_,_=cm.recover(f,z); v0=float(objective(cm.P,x)); assert violation(cm.P,x)<1e-7; f2,z2=shift(cm,f,z); x2,_,_=cm.recover(f2,z2); assert violation(cm.P,x2)<1e-7,violation(cm.P,x2)
        for sp in specs:
            st,v=inph(cm,sp,f2,z2,Ts); ok=st=='Optimal' and v>=v0-float(os.environ.get('TOL','.05')); bad+=not ok
            if ok: dif.append(v-v0)
            else: print('NOT CONTAINED',sp,st,v,v0,flush=True)
        vs.append(v0)
    test(f,z); base=[(f,z)]
    for fn in sys.argv[5:]:
        q=np.load(fn); r=full(cm,q['f'],[int(v>.5) for v in q['z']],3)
        if r and r[2]: x=r[2][2]; f1=np.array([x[a[0]] for a in cm.arcs]); z1=[round(x[a[4]]) for a in cm.arcs]; test(f1,z1); base.append((f1,z1))
    early=[i for i,a in enumerate(cm.arcs) if a[3]<=Ts and a[6]>=a[5] and a[6]>0 and (a[1] not in cm.S or cm.D.sup[a[1],a[3]]>0)]; tr=0
    while len(vs)<N and time.time()-t0<float(os.environ.get('SEC','50')):
        f0,z0=base[rng.integers(len(base))]; z1=list(z0); g=np.array(f0,float); on=[i for i in early if z1[i]]; tr+=1
        for _ in range(int(rng.integers(1,3))): i=on[rng.integers(len(on))]; z1[i]=0; g[i]=0
        for _ in range(int(rng.integers(0,3))):
            i=early[rng.integers(len(early))]; a=cm.arcs[i]
            if any(z1[k] and cm.arcs[k][3]==a[3] and (cm.arcs[k][2]==a[1] or cm.arcs[k][1]==a[2]) for k in early): continue
            z1[i]=1; g[i]=max(g[i],a[5])
        try: r=full(cm,g,z1,1,int(rng.integers(10**6)))
        except Exception as e: continue
        if r and r[2] and r[2][1]<1e-7: x=r[2][2]; test(np.array([x[a[0]] for a in cm.arcs]),[round(x[a[4]]) for a in cm.arcs])
    print('mpbp_'+n,'end-stage model, specs',specs,'MC',os.environ.get('MC','0'),'true points',len(vs),'of',tr,'trials, different values',len({round(v,3) for v in vs}),'range %.1f to %.1f'%(min(vs),max(vs)),'not contained',bad,'model minus true value %.3f to %.3f'%(min(dif),max(dif)),flush=True)
