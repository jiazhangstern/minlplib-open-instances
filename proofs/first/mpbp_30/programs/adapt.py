"""thresholds of single tanks that exclude a relaxed plan: solve the plan (transfers fixed), add a threshold at the content quality where the outflow differs most from the content, repeat.
python work/adapt.py NN FILE CUT ROUNDS        prints the list VV"""
import sys,os,time; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
from fixtri import *
def sol(cm,z,sp,VV,tr=True,sec=60):
    cm.VV=VV; m=buildc(cm,sp,th=1e-5); w=tri.tanks(cm); cm.VV={}; on={i for i in range(len(z)) if z[i]>.5}
    if tr: tri.add(m,cm,True)
    elif w: tri.add(m,cm,only=w)
    for i in m.keep: m.l[m.z[i]]=m.u[m.z[i]]=float(i in on)
    h=m.model(); [h.setOptionValue(k,v) for k,v in (('output_flag',False),('threads',1),('time_limit',sec),('mip_rel_gap',1e-6))]; h.run(); s=h.modelStatusToString(h.getModelStatus()); return m,h,s
def adapt(cm,z,sp,cut,rounds=40,VV=None,per=2,verbose=False,tl=100.,tr=True,gap=.004):
    VV={k:set(v) for k,v in (VV or {}).items()}; t0=time.time(); lo=[min(qs) for qs,U in quals(cm)]; hi=[max(qs) for qs,U in quals(cm)]; w_=[p.split(';') for p in sp.split('/')]; La=layers(cm)
    for r in range(rounds):
        m,h,s=sol(cm,z,sp,VV,tr)
        if s=='Infeasible': return -1.,VV,r
        ub=h.getInfo().mip_dual_bound
        if verbose: print('round',r,'bound %.2f'%ub,'thresholds',sum(map(len,VV.values())),'%.1fs'%(time.time()-t0),flush=True)
        if ub<=cut or time.time()-t0>tl: return ub,VV,r
        x=np.array(h.getSolution().col_value); E=[]
        for i in m.Qf[0]:
            if z[i]<.5: continue
            a=cm.arcs[i]; b,t=a[1],a[3]; I=x[m.inv[b,t-1]]; f=x[m.f[i]]
            if f<1e-6 or I<1e-6: continue
            for q in range(len(lo)):
                c=x[m.QI[q][b,t-1]]/I+lo[q]; u=x[m.Qf[q][i]]/f+lo[q]; E.append((abs(c-u)*f,q,b,round(c,3 if gap>.002 else 4)))
        E.sort(reverse=True); k=0
        for e,q,b,v in E:
            if e<1e-3: break
            S=VV.setdefault((q,b),set())
            if lo[q]+.005<v<hi[q]-.005 and all(abs(v-u)>gap for u in S): S.add(v); k+=1
            if k>=per: break
        if not k: return ub,VV,r
    return ub,VV,rounds
def reduce(cm,z,sp,cut,VV,tr=True,tl=60.,keep={}):
    """leaves out thresholds that are not needed for bound <= cut"""
    t0=time.time(); VV={k:set(v) for k,v in VV.items() if v}
    for k,v in sorted([(k,v) for k,S in VV.items() for v in S],key=lambda q:(q[0][0]!=9,str(q))):          # source rows (key 9) first

        if time.time()-t0>tl: break
        if v in keep.get(k,()): continue
        W={a:(S-{v} if a==k else set(S)) for a,S in VV.items()}; m,h,s=sol(cm,z,sp,W,tr)
        if s=='Infeasible' or h.getInfo().mip_dual_bound<=cut: VV=W
        elif k[0]==9 and v==2:          # the source rows are needed: also without their McCormick rows?
            W=dict(VV); W[k]={1.}; m,h,s=sol(cm,z,sp,W,tr)
            if s=='Infeasible' or h.getInfo().mip_dual_bound<=cut: VV=W
    return {k:S for k,S in VV.items() if S}
if __name__=='__main__':
    n,fn,cut,R=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); cm=CM('mpbp_'+n); z=np.load(fn)['z']; ub,VV,r=adapt(cm,z,'/'.join(LEV.split('#')[0].split('|')),cut,R,verbose=True,tr='notri' not in sys.argv); f=lambda VV:{k:sorted(map(float,v)) for k,v in VV.items()}; print('ADAPT bound %.2f after %d rounds'%(ub,r),sum(map(len,VV.values())),f(VV))
    if ub<=cut: W=reduce(cm,z,'/'.join(LEV.split('#')[0].split('|')),cut,VV,'notri' not in sys.argv); print('REDUCED',sum(map(len,W.values())),f(W))
