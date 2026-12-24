"""phase model for the mpbp instances with tanks fed only from supplies: after the last supply period Ts no tank changes its composition, so the rest is an end value.
Upper bound used for the tail: every unit left in a tank earns at most the price of a customer it qualifies for; at least one transfer for every later demand period with a positive minimum.
python ph.py NN SECONDS SEED [T1:lo:hi] [S:lo:hi] [par:..] ; proves objective <= max(cutoff, bound)"""
import sys; sys.path[:0]=['work','.']
from mpc import *
def phase(cm,seed,prio=10000,tail=False,sh=False,th=0.):
    D,P=cm.D,cm.P; Ts=max(t for s in cm.S for t in range(cm.T) if D.sup[s,t]>0); full=cm.T; late=[a for a in cm.arcs if a[3]>Ts]; idx=[i for i,a in enumerate(cm.arcs) if a[3]>Ts]
    price={}; fix=set()
    for i in idx:
        a=cm.arcs[i]
        if a[1] in D.S: continue
        price.setdefault((a[1],a[2]),set()).add(float(cm.c[i])); fix.add(float(cm.cb[i]))
    assert all(len(v)==1 for v in price.values()) and max(fix)<0; price={k:v.pop() for k,v in price.items()}; cbm=max(fix)
    n2=0; lo2={d:0. for d in cm.Dn}; hi2={d:0. for d in cm.Dn}
    for d in cm.Dn:
        for t in range(Ts+1,full):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; lo2[d]+=float(P.lb[j]); hi2[d]+=float(P.ub[j]); n2+=P.lb[j]>0; assert P.g.get(j,0)==0
    cm.T=Ts+1; keepall=cm.arcs; cm.arcs=[a if a[3]<=Ts else a[:5]+(1.,0.)+a[7:] for a in cm.arcs]       # upper limit 0 removes the late arcs
    m=lean(cm,seed,True,prio,sh=sh,th=th); d_=m.data; m.data=d_; f,z,I,A,p=(d_[k] for k in 'fzIAp'); R=cm.nS-1; comp=lambda r,G,F_:r[-1]*F_+quicksum((r[s]-r[-1])*G[s] for s in range(R)); F={};w={}; m.freeTransform() if False else None
    for b in cm.B:
        for d in cm.Dn:
            if price.get((b,d),-1)<=0 and lo2[d]<=0: continue
            F[b,d]=m.addVar(lb=0,ub=float(cm.cap[b,Ts]),name='E%d_%d'%(b,d)); w[b,d]=m.addVar(vtype='B',name='w%d_%d'%(b,d)); m.addCons(F[b,d]<=float(cm.cap[b,Ts])*w[b,d])
            for r in cm.cuts[d]:
                r=[float(v) for v in r]; M=max(r); m.addCons(comp(r,[p[b,s,Ts] for s in range(R)],1)<=M*(1-w[b,d])+th*max(map(abs,r))); m.addCons(comp(r,[A[b,s,Ts] for s in range(R)],I[b,Ts])<=M*float(cm.cap[b,Ts])*(1-w[b,d])+th*max(map(abs,r)))
        m.addCons(quicksum(F[b,d] for d in cm.Dn if (b,d) in F)<=I[b,Ts])
    G={}
    for b in cm.B:       # composition of what is delivered later (linear: the tank content never changes composition again)
        L=[d for d in cm.Dn if (b,d) in F]
        for d in L:
            G[b,d]=[m.addVar(lb=0,ub=float(cm.cap[b,Ts]),name='EG%d_%d_%d'%(b,d,s)) for s in range(R)]; m.addCons(quicksum(G[b,d])<=F[b,d])
            for r in cm.cuts[d]: m.addCons(comp([float(v) for v in r],G[b,d],F[b,d])<=th*max(abs(float(v)) for v in r))
        for s in range(R): m.addCons(quicksum(G[b,d][s] for d in L)<=A[b,s,Ts])
        m.addCons(quicksum(F[b,d]-quicksum(G[b,d]) for d in L)<=I[b,Ts]-quicksum(A[b,s,Ts] for s in range(R)))
    for d in cm.Dn:
        L=[F[b,d] for b in cm.B if (b,d) in F]
        if L: m.addCons(quicksum(L)<=hi2[d]); m.addCons(quicksum(L)>=lo2[d])
    fixc=cbm*n2
    if tail:       # exact tail: which tank serves which later period (branched on last)
        X={}; Y={}
        for d in cm.Dn:
            for t in range(Ts+1,full):
                j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=[b for b in cm.B if (b,d) in F]
                if not L: continue
                for b in L:
                    a_=[a for a in keepall if a[1]==b and a[2]==d and a[3]==t][0]; Y[b,d,t]=m.addVar(vtype='B',name='Y%d_%d_%d'%(b,d,t)); X[b,d,t]=m.addVar(lb=0,ub=min(float(a_[6]),float(cm.cap[b,Ts])),name='X%d_%d_%d'%(b,d,t)); m.chgVarBranchPriority(Y[b,d,t],-1000); m.addCons(X[b,d,t]<=min(float(a_[6]),float(cm.cap[b,Ts]))*Y[b,d,t]); m.addCons(X[b,d,t]>=float(a_[5])*Y[b,d,t]); m.addCons(Y[b,d,t]<=w[b,d])
                m.addCons(quicksum(X[b,d,t] for b in L)<=float(P.ub[j])); m.addCons(quicksum(X[b,d,t] for b in L)>=float(P.lb[j]))
                if P.lb[j]>0: m.addCons(quicksum(Y[b,d,t] for b in L)>=1)
        for (b,d),v in F.items(): m.addCons(quicksum(X[b,d,t] for t in range(Ts+1,full) if (b,d,t) in X)==v)
        NY=m.addVar(vtype='I',lb=n2,ub=len(Y),name='NY'); m.addCons(NY==quicksum(Y.values())); fixc=cbm*NY
    m.setObjective(quicksum(float(cm.c[i])*f[i]+float(cm.cb[i])*z[i] for i in d_['keep'])+quicksum(price[k]*F[k] for k in F)+fixc,'maximize'); return m,dict(Ts=Ts,n2=n2,price=price,F=F,w=w,arcs=keepall,full=full,lo2=lo2)
if __name__=='__main__':
    nm='mpbp_'+sys.argv[1]; tl=float(sys.argv[2]); seed=int(sys.argv[3]); opt=sys.argv[4:]; t0=time.time(); cm=CM(nm); o_=float(open('work/sol/'+nm+'.sol').readline().split()[1]); m,q=phase(cm,seed,tail='tail' in opt,sh='sh' in opt,th=float(([o[3:] for o in opt if o.startswith('th=')]+['0'])[0])); cut=o_-5e-5*abs(o_)
    for o in opt:
        if o[:3]=='T1:': v=m.data['N']['T']; lo,hi=map(float,o[3:].split(':')); m.addCons(v>=lo); m.addCons(v<=hi)
        if o[:2]=='S:': lo,hi=map(float,o[2:].split(':')); e=quicksum(m.data['z'][i] for i in m.data['keep'] if cm.arcs[i][1] in cm.D.S); m.addCons(e>=lo); m.addCons(e<=hi)
        if o[:7]=='cutoff:': cut=float(o[7:])
        if o[:4]=='mix:':
            from mixbr import Mix
            u=o[4:].split(':'); BR=Mix(m,cm,float(u[0]),int(u[1]) if len(u)>1 else 9999); m.includeBranchrule(BR,'mix','share branching',1000000,-1,1.)
        if o in('wp','wyp'):      # branch first on which tanks still deliver after the last supply period (and then on filling / draining)
            for v in q['w'].values(): m.chgVarBranchPriority(v,20002)
            if o=='wyp':
                for v in m.data['y'].values(): m.chgVarBranchPriority(v,20001)
        if o[:2]=='W:':       # W:34.7 = tanks 3,4,7 deliver after the last supply period, no other tank does (tanks written with a dot between them)
            on={int(k) for k in o[2:].split('.') if k}
            for (b,d),v in q['w'].items(): m.addCons(v==0) if b not in on else None
            for b in on: m.addCons(quicksum(v for (b2,d),v in q['w'].items() if b2==b)>=1)
        if o[:2] in('SE','DE') and o[2:3].isdigit():      # SE6:lo:hi / DE6:lo:hi = fillings from supplies / deliveries up to period 6
            k,lo,hi=o[2:].split(':'); e=[m.data['z'][i] for i in m.data['keep'] if (cm.arcs[i][1] in cm.D.S)==(o[0]=='S') and (o[0]=='S' or cm.arcs[i][2] in cm.Dn) and cm.arcs[i][3]<=int(k)]; m.addCons(quicksum(e)>=float(lo)); m.addCons(quicksum(e)<=float(hi))
    for o in opt:
        if o.startswith('dl='): m.setParam('limits/dual',o_+float(o[3:])*abs(o_))
    m.setObjlimit(cut); settings(m,(['par:propagating/obbt/freq=-1','par:separating/rlt/freq=-1'] if 'fs' in opt else ['sepf'])+[o for o in opt if o[:4]=='par:']); m.setParam('limits/time',tl); m.setParam('display/verblevel',4 if 'v' in opt else 0); m.setParam('display/freq',1000); __import__('runinfo').show(m,seed,tl,opt) if 'v' in opt else None; m.optimize(); print('RESULT',nm,m.getStatus(),'bound %.4f'%m.getDualbound(),'best known %.4f'%o_,'root %.4f'%m.getDualboundRoot(),'nodes',m.getNNodes(),'vars',m.getNVars(False),'%.0fs'%(time.time()-t0),'late transfers',q['n2'],'Ts',q['Ts'],opt,flush=True)
    SL=[(m.getSolObjVal(s),{i:round(m.getSolVal(s,m.data['z'][i])) for i in m.data['keep']}) for s in m.getSols()[:3]]; best=o_
    for v,zz in SL:
        print('   relaxed solution',round(v,4),'S',sum(zz[i] for i in zz if cm.arcs[i][1] in cm.D.S),'T1',sum(zz.values()),flush=True)
        if v<=best+1e-6: continue
        c2=CM(nm); m2=lean(c2,1,True,10000)       # full model with the early transfers fixed
        for i in m2.data['keep']:
            if c2.arcs[i][3]<=q['Ts']: u=zz.get(i,0); m2.chgVarLb(m2.data['z'][i],u); m2.chgVarUb(m2.data['z'][i],u)
        m2.setObjlimit(best-1e-3); m2.setParam('limits/time',60); m2.setParam('limits/gap',1e-9); m2.setParam('display/verblevel',0); m2.optimize(); print('   completion',m2.getStatus(),'bound %.4f'%m2.getDualbound(),flush=True)
        for s2 in m2.getSols()[:2]:
            f_=np.zeros(len(c2.arcs)); z_=[0]*len(c2.arcs)
            for i in m2.data['keep']: z_[i]=round(m2.getSolVal(s2,m2.data['z'][i])); f_[i]=m2.getSolVal(s2,m2.data['f'][i]) if z_[i] else 0.
            best=max(best,finish(c2,f_,z_,None,best,'phase') or -1e99); best=max(best,float(open('work/sol/'+nm+'.sol').readline().split()[1]))
