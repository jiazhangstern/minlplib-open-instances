"""neighbourhood search on the lean source model.  python mplns.py NAME SECONDS SEED"""
import sys; sys.path[:0]=['work','.']
from mpc import *
def load(cm):
    d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/'+cm.P.name+'.sol')}; x=[d_.get(v,0.) for v in cm.P.vn]; return d_['objvar'],[1 if x[a[4]]>.5 else 0 for a in cm.arcs]
def main(nm,tl,seed):
    t0=time.time(); rng=np.random.default_rng(seed); cm=CM(nm); m=lean(cm,seed); D=m.data; keep=D['keep']; T=cm.T; B=list(cm.B); La=layers(cm); best,z=load(cm); print(nm,'start %.4f'%best,'arcs',sum(z),'T',T,'tanks',len(B),flush=True); frac=.35; it=0; stat={}
    m.setParam('display/verblevel',0); m.setParam('limits/solutions',-1)
    while time.time()-t0<tl:
        b2,z2=load(cm)
        if b2>best+1e-6: best,z=b2,z2
        kind=rng.choice(['win','tank','any','mix','tw']); fr=frac*float(rng.uniform(.6,1.4))
        if kind=='win': w=max(1,min(T,round(fr*T+.3))); s=rng.integers(0,T-w+1); free=lambda a:s<=a[3]<s+w
        elif kind=='tank': k=max(2,round(min(.95,1.6*fr)*len(B))); S=set(rng.choice(B,min(k,len(B)),replace=False).tolist()); free=lambda a:all(v in S for v in (a[1],a[2]) if v in cm.B)
        elif kind=='any': k=max(1,round(.6*fr*len(B))); S=set(rng.choice(B,min(k,len(B)),replace=False).tolist()); free=lambda a:any(v in S for v in (a[1],a[2]))
        elif kind=='tw': w=max(2,min(T,round(1.8*fr*T))); s=rng.integers(0,T-w+1); k=max(2,round(min(.95,1.8*fr)*len(B))); S=set(rng.choice(B,min(k,len(B)),replace=False).tolist()); free=lambda a:s<=a[3]<s+w and all(v in S for v in (a[1],a[2]) if v in cm.B)
        else: used={v for i,a in enumerate(cm.arcs) if z[i] for v in (a[1],a[2]) if v in cm.B}; ex=[b for b in B if b not in used]; S=used|set(rng.choice(ex,min(len(ex),2),replace=False).tolist() if ex else []); q=.5+fr; pick={i for i in range(len(cm.arcs)) if rng.random()<q}; free=lambda a,S=S:all(v in S for v in (a[1],a[2]) if v in cm.B)
        m.freeTransform(); nf=0
        for i in keep:
            a=cm.arcs[i]; f=free(a) and (kind!='mix' or i in pick or z[i]); nf+=bool(f); m.chgVarLb(D['z'][i],0. if f else float(z[i])); m.chgVarUb(D['z'][i],1. if f else float(z[i]))
        m.setObjlimit(best+2e-6*abs(best)); m.setParam('randomization/randomseedshift',int(rng.integers(1,10**6))); m.setParam('limits/time',min(25.,max(1.,tl-(time.time()-t0)))); m.setParam('limits/bestsol',3); m.setParam('propagating/obbt/freq',-1); m.setHeuristics(ps.SCIP_PARAMSETTING.DEFAULT if rng.random()<.6 else ps.SCIP_PARAMSETTING.OFF); m.setSeparating(ps.SCIP_PARAMSETTING.FAST)
        m.optimize(); st=m.getStatus(); it+=1; imp=False
        for q in m.getSols()[:2]:
            f=np.zeros(len(cm.arcs)); zz=[0]*len(cm.arcs)
            for i in keep: zz[i]=round(m.getSolVal(q,D['z'][i])); f[i]=m.getSolVal(q,D['f'][i]) if zz[i] else 0.
            b2=finish(cm,f,zz,None,best,'lns %s nf %d %.0fs'%(kind,nf,time.time()-t0))
            if b2>best+1e-7: imp=True; best,z=load(cm); break
        s=stat.setdefault(kind,[0,0,0]); s[0]+=1; s[1]+=st=='timelimit'; s[2]+=imp
        if not imp: frac=frac*.93 if st=='timelimit' else min(1.2,frac*1.06)
    print('RESULT_LNS',nm,'best %.6f'%best,'iterations',it,'frac %.2f'%frac,'per kind (runs, timeouts, gains)',stat,flush=True)
if __name__=='__main__': main(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]))
