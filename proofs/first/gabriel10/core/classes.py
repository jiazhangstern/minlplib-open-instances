"""classes.py: the classes that cover all plans of gabriel10, and their settings for core.py.
 no8 : tank 8 does not deliver.   z<k>n<i> : tank 8 delivers, tank k is the first of ORD that delivers, i lots go from supply 10 to tank 8 (3 = three or more).   Gn<i> : tank 8 delivers, no tank of ORD.
   classes.py list                          names
   classes.py run CLASS SEED SECONDS TARGET one class (result line on the screen)
   classes.py check SECONDS SEED COUNT [PLAN.npy...]    random feasible plans (and the stored points) must be feasible for the model of their class with the same value"""
import sys
ORD=(9,11,12,14,5,4,6,0); REST=(10,3,15,1,2,7)
def names(): return ['no8']+['z%dn%d'%(z,i) for z in reversed(ORD) for i in range(4)]+['Gn%d'%i for i in range(4)]
def setting(c):
    """IN (tanks that may deliver), TS (tanks with a schedule), list of sets of tanks (one of each set delivers), lots from supply 10 to tank 8, exact contents"""
    if c=='no8': return set(range(16))-{8},{13},[],None,''
    n=int(c[-1]); lots=(n,n) if n<3 else (3,20)
    if c[0]=='G': return {8,13}|set(REST),{8,13},[{8}],lots,('t8:5' if n else '')
    z=int(c[1:c.index('n')]); return {8,13}|set(ORD[ORD.index(z):])|set(REST),{8,13,z},[{8},{z}],lots,''
def class_of(U,n10):
    if 8 not in U: return 'no8'
    n=min(3,n10); z=next((z for z in ORD if z in U),None); return 'Gn%d'%n if z is None else 'z%dn%d'%(z,n)
if __name__=='__main__' and sys.argv[1]=='list': print(' '.join(names()))
elif __name__=='__main__':
    import os,time; os.environ['LIGHT']='1'; from core import *; a=list(sys.argv)
    def rows(l): return [] if l is None else [(float(l[0]),{('N','S10>T8'):1.},float(l[1]))]
    mk=lambda M:[{(z,d) for z in S for d in DD if (z,d) in VV} for S in M]
    if a[1]=='run':
        # first the setting of the class; if a plan with this value exists there and tank 8 has no exact contents yet, again with them
        IN,TS,M,l,ph=setting(a[2]); T0=time.time(); phs=[ph]+(['t8:5'] if ph=='' and 8 in TS else [])
        for p_ in phs:
            os.environ['PH']=p_; r=None; o={} if p_==phs[-1] else dict(mip_max_improving_sols=1)
            while r is None or (r[6] is not None and NEWK[0] and time.time()-T0<float(a[4])): NEWK[0]=0; r=runc('%s_s%s'%(a[2],a[3]),float(a[4]),int(a[3]),1,IN,TS,mk(M),float(a[5]),rows(l),**o)
            if r[0]=='Infeasible': break
            if p_!=phs[-1]: print('   without exact contents of tank 8:',r[0],r[1],'%.0fs'%(time.time()-T0),flush=True)
        print('CLASS',a[2],'seed',a[3],'target',a[5],'exact',os.environ['PH'] or '-','cuts',os.environ.get('TCUTS','-'),'->',r[0],'value',r[1],'bound',None if r[0]=='Infeasible' else round(r[2],6),'nodes',r[3],r[4],'%.0fs'%(time.time()-T0),flush=True)
        if r[6] is not None: print(plan(r[7],r[6]))
    else:
        import repair as RP,glob; RP.keepbest=lambda *a:None; rng=np.random.default_rng(int(a[3])); m0=Model.solve; T0=time.time(); P0=[pt(f) for f in sorted(glob.glob('../point_*.npy'))]; k=0; bad=0; cnt=Counter()
        def test(V):
            global bad
            U={dl[f] for f in dl if V[f]>1e-7}; n10=sum(V[f]>1e-7 for f in arc['S10>T8'].values()); c=class_of(U,n10); IN,TS,M,l,ph=setting(c); os.environ['PH']=ph if 8 not in U else (ph or 't8:5'); assert U<=IN
            out={}
            def fake(s,tl,seed=1,threads=1,log=None,gap=1e-5,lp=False,start=None,**o):
                # flows within 1e-5 of the plan: integer variables of the model; then the flows of the plan themselves and the smallest violation v common to all rows (linear program)
                if lp: return m0(s,tl,seed,threads,None,gap,True,None)
                def fl(d,e):
                    tot=defaultdict(lambda:[0.,0])
                    for f in SW:
                        on=V[f]>1e-7; n=NAME[f]; tot[n][0]+=V[f]*on; tot[n][1]+=on
                        if f in s.ix: i=s.ix[f]; s.lb[i]=max(0.,V[f]-d)*on; s.ub[i]=(V[f]+d)*on; i=s.ix[SW[f]]; s.lb[i]=s.ub[i]=float(on)
                    for n,(x_,k_) in tot.items():
                        if ('F',n) in s.ix: i=s.ix['F',n]; s.lb[i]=max(0.,x_-e); s.ub[i]=x_+e; i=s.ix['N',n]; s.lb[i]=s.ub[i]=float(k_)
                for w in (1e-5,1e-4,1e-3):
                    fl(w,100*w); r=m0(s,300,seed,threads,None,gap)
                    if r[3] is not None: break
                else: return r
                fl_=fl; lb,ub,it,c,R0=list(s.lb),list(s.ub),list(s.it),list(s.c),s.rows; fl(0.,1e-12)
                for i,k_ in enumerate(it):
                    if k_: s.lb[i]=s.ub[i]=float(round(r[3][i])); s.it[i]=0
                s.var('viol',0.,10.,-1.); s.c=[0.]*len(c)+[-1.]; s.rows=[(a_,{**d_,'viol':1.},1e30) for a_,d_,b_ in R0 if a_>-1e29]+[(-1e30,{**d_,'viol':-1.},b_) for a_,d_,b_ in R0 if b_<1e29]; q2=m0(s,300,seed,threads,None,gap,True,None); out['v']=None if q2[3] is None else float(q2[3][s.ix['viol']]); out['w']=w
                if out['v'] is None or out['v']>=1e-7:      # integer variables free again
                    for i,k_ in enumerate(it):
                        if k_: s.it[i]=1; s.lb[i],s.ub[i]=lb[i],ub[i]
                    for f in SW:
                        if f in s.ix: i=s.ix[SW[f]]; s.lb[i]=s.ub[i]=float(V[f]>1e-7)
                    q2=m0(s,120,seed,threads,None,gap,mip_abs_gap=1e-9); out['v2']=out['v']; out['v']=None if q2[3] is None else float(q2[3][s.ix['viol']])
                del s.ix['viol']; s.lb,s.ub,s.it,s.c,s.rows=lb,ub,it,c,R0; return m0(s,300,seed,threads,None,gap)
            Model.solve=fake
            try: r=runc('chk%d'%os.getpid(),100,1,1,IN,TS,mk(M),total(V)-1e-3,rows(l),quiet=True)
            finally: Model.solve=m0
            ok=out.get('v') is not None and out['v']<1e-6; cnt[c]+=1; bad+=not ok; np.save(OUT+'rp_%s_%d_%d.npy'%(c,os.getpid(),sum(cnt.values())),np.array([V[j] for j in keep])); print('plan',c,'delivering',sorted(U),'lots',n10,'value %.5f'%total(V),'violation of the plan %.1e'%max([float(b[3]) for b in simulate(V)[1]]+[0.]),'| model: boxes',out.get('w'),'value',r[1],'smallest row violation with the exact flows',out.get('v'),'OK' if ok else '*** NOT IN THE MODEL',flush=True)
        for V in ([pt(f) for f in a[5:]] if len(a)>5 else P0): test(V)
        names_=sorted({NAME[f] for f in SW})
        while k<int(a[4]) and time.time()-T0<float(a[2]):
            # a random tank z gets free supplies and high prices for its deliveries; random number of lots from supply 10 to tank 8 (high price or price below zero)
            V0=P0[int(rng.integers(len(P0)))]; z=int(rng.choice([int(v) for v in os.environ['ZS'].split(',')])) if 'ZS' in os.environ else int(rng.choice(ORD if rng.random()<.7 else REST)); g0=dict(P.g); P.g={j:v*(1+.2*rng.normal()) for j,v in g0.items()}; d=str(rng.choice([d for d in DD if 'T%d>%s'%(z,d) in arc])); w_=int(rng.integers(0,2))
            A1=[n for n in ['T%d>%s'%(z,d),'S5>T%d'%z,'S7>T%d'%z,'T8>D1','S5>T8'] if n in arc]; A2=[n for n in ['S10>T%d'%z,'S7>T8','S10>T8'] if n in arc]; ex=[f for n in A1 for f in arc[n].values()]+[f for n in A2 for f in rng.choice(list(arc[n].values()),6,replace=False)]
            for f in arc['T%d>%s'%(z,d)].values(): P.g[f]=100.
            for f in arc['T8>D1'].values(): P.g[f]=100.
            up=float(rng.choice([-30.,30.]))
            for f in arc['S10>T8'].values(): P.g[f]=P.g.get(f,0.)+up
            try: q_=RP.repair([V0],w_,float(os.environ.get('GEN','40')),int(rng.integers(1e6)),warm=[V0],extra=[int(f) for f in ex])
            finally: P.g=g0
            if q_[3] is None: continue
            V=dict(q_[3]); V={j:(0. if j in SW and v<=1e-7 else v) for j,v in V.items()}
            if max([float(b[3]) for b in simulate(V)[1]]+[0.])>1e-6: continue
            k+=1; test(V)
        print('plans',sum(cnt.values()),'per class',dict(cnt),'not in the model',bad)
