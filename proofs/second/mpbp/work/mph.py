"""mpbp heuristic: MILP relaxation (HiGHS, perturbed objective) -> fixed-design NLP -> LNS with SCIP.  python mph.py NAME SECONDS SEED"""
from mps import *; import highspy, tempfile
def names(m,vals,cm):
    n=len(cm.arcs); d=m.data; g=lambda v:vals.get(v.name,0.)
    z=[round(g(v)) for v in d['z']]; f=np.array([g(v) if z[i] else 0. for i,v in enumerate(d['f'])]); A={(b,t):np.array([max(0.,g(d['A'][b,s,t])) for s in range(cm.nS)]) for b in cm.B for t in range(cm.T)}; return f,z,A
def load(fn):
    f=open(fn); d={}
    for l in f: a,b=l.split(); d[a]=float(b)
    return d
def main(nm,tl,seed):
    t0=time.time(); rng=np.random.default_rng(seed); cm=CM(nm); best=None; pt='work/sol/'+nm+'.sol'
    if not os.path.exists(pt):
        m=build(cm,seed,relax=True); fn='work/tmp_%s_%d.mps'%(nm,seed); m.writeProblem(fn,verbose=False); k=0
        while time.time()-t0<tl*.6 and best is None and not os.path.exists(pt):
            H=highspy.Highs(); H.setOptionValue('output_flag',False); H.readModel(fn); H.setOptionValue('threads',1); H.setOptionValue('random_seed',int(seed*100+k)); H.setOptionValue('time_limit',float(min(12+6*k,30))); H.setOptionValue('mip_rel_gap',.05); lp=H.getLp(); c=np.array(lp.col_cost_)
            if k: 
                for j in np.where(c!=0)[0]: H.changeColCost(int(j),float(c[j]*rng.uniform(.5,1.5)))
            H.run(); s=H.getSolution()
            if not s.value_valid: print('  milp',k,'no solution',H.getModelStatus(),'%.0fs'%(time.time()-t0),flush=True); k+=1; continue
            vals=dict(zip(lp.col_names_,s.col_value)); f,z,A=names(m,vals,cm); best=finish(cm,f,z,A,best,'milp %d %.0fs'%(k,time.time()-t0)); k+=1
    if best is None and not os.path.exists(pt): print('NOPOINT',nm,flush=True); return
    # LNS
    m=build(cm,seed); m.setParam('display/verblevel',0); m.setParam('limits/time',15); it=0; imp=0; w0=2; n=len(cm.arcs)
    while time.time()-t0<tl:
        d=load(pt); cur=d.pop('objvar'); zc=[d.get(cm.P.vn[a[4]],0)>.5 for a in cm.arcs]; mode=rng.integers(3)
        if mode==0: w=int(rng.integers(2,max(3,min(cm.T,5))+1)); t1=int(rng.integers(0,cm.T-w+1)); free=[t1<=a[3]<t1+w for a in cm.arcs]
        elif mode==1: k=min(len(cm.B),int(rng.integers(2,5))); S=set(rng.choice(cm.B,k,replace=False).tolist()); free=[a[1] in S or a[2] in S for a in cm.arcs]
        else: S=set(rng.choice(cm.B,max(2,len(cm.B)//2),replace=False).tolist()); w=min(cm.T,int(rng.integers(3,8))); t1=int(rng.integers(0,cm.T-w+1)); free=[(a[1] in S or a[2] in S) and t1<=a[3]<t1+w for a in cm.arcs]
        m.freeTransform(); dz=m.data['z']
        for i,a in enumerate(cm.arcs):
            if a[1] in cm.B and a[3]==0: continue
            m.chgVarLb(dz[i],0 if free[i] else float(zc[i])); m.chgVarUb(dz[i],1 if free[i] else float(zc[i]))
        ws=warm(cm,m,[d.get(v,0.) for v in cm.P.vn]); m.setParam('limits/solutions',-1); m.setParam('randomization/randomseedshift',int(rng.integers(1e6))); m.optimize(); it+=1
        if m.getNSols(): 
            b2=process(cm,m,m.getBestSol(),cur,'lns %d mode %d %s warm %s %.0fs'%(it,mode,m.getStatus(),ws,time.time()-t0))
            if b2>cur: imp+=1
    print('END',nm,'best',float(open(pt).readline().split()[1]),'its',it,'imp',imp,flush=True)
if __name__=="__main__": main(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]))
