"""core.py TAG SECONDS SEED THREADS IN TS MUST TARGET [ROW...]: small relaxation.  Tanks TS keep their time schedule; the other tanks count only in total (flow F, lots N, contents in total);
 the supplies send to them in one joint flow per period (fa <= na, na integer).  Every row of the merged model that needs a dropped variable is dropped, or weakened to the totals (first-delivery cuts).
 env PH="8:K:G,13:K:G": exact phases (iph.py) for these tanks"""
import os; import iph; from iph import *; import cell; from cell import offs,parse
def shrink(m,TS):
    TS=set(TS); inside=lambda y:y[0]!='T' or int(y[1:]) in TS; TA={n for n in ARC if (inside(SRC[n]) and inside(DST[n])) or (SRC[n][0]=='T' and inside(SRC[n])) or (DST[n][0]=='T' and inside(DST[n]))}; W={}; drop=set()
    # variables
    for f in SW:
        n=NAME[f]
        if n in TA: continue
        if SRC[n][0]=='S': W[f]=('fa',SRC[n],PER[f]); W[SW[f]]=('na',SRC[n],PER[f])
        elif DST[n][0]=='D': W[f]=('fa','R>'+DST[n],PER[f]); W[SW[f]]=('na','R>'+DST[n],PER[f])      # deliveries of the tanks outside TS, together
        else: drop|={f,SW[f]}
    for z in nd:
        if TP[z][0] not in TS: drop|={('y',z),nd[z][3]}
    for j in m.ix:
        if isinstance(j,tuple) and j[0]=='tin' and j[1] not in TS: drop.add(j)
        if isinstance(j,tuple) and j[0]=='dst' and j[2] not in TA: drop.add(j)
        if isinstance(j,tuple) and j[0]=='u' and len(j)==4 and j[1] not in TS: drop.add(j)
    grp=defaultdict(set); [grp[w].add(j) for j,w in W.items()]; s=Model(); s.off=m.off; s.sm=m.sm; s.nm=m.nm; s.TA=TA
    for j,i in m.ix.items():
        if j not in drop and j not in W: s.var(j,m.lb[i],m.ub[i],m.c[i],m.it[i])
    for w,js in grp.items():
        c={m.c[m.ix[j]] for j in js}; assert len(c)==1 or True
        s.var(w,0.,float(sum(m.ub[m.ix[j]]>0 for j in js)),0.,int(w[0]=='na'))
        if w[0]=='fa': s.row(-1e30,{w:1.,('na',)+w[1:]:-1.},0.)
    # objective: totals (same value)
    s.c=[0.]*len(s.ub)
    for n in ARC:
        if ('F',n) in s.ix: s.c[s.ix['F',n]]=Fc[n]; s.c[s.ix['N',n]]=Nc[n]
    nd_=0
    zero={j for j,i in m.ix.items() if m.lb[i]==0. and m.ub[i]==0.}
    grp={w:js-zero for w,js in grp.items()}
    for a,r,b in m.rows:
        r={j:v for j,v in r.items() if j not in zero}
        if not r: assert a<=1e-9 and b>=-1e-9; continue
        if any(j in drop for j in r): nd_+=1; continue
        ws=defaultdict(dict)
        for j,v in r.items():
            if j in W: ws[W[j]][j]=v
        if not ws: s.rows.append((a,r,b)); continue
        if len(r)==2 and all(j in W for j in r): nd_+=1; continue     # one flow <= its switch: replaced by fa <= na
        ok=all(len(set(d.values()))==1 and set(d)==grp[w] for w,d in ws.items())
        if not ok:
            nd_+=1; continue
        q_={j:v for j,v in r.items() if j not in W}
        for w,d in ws.items(): q_[w]=next(iter(d.values()))
        s.rows.append((a,q_,b))
    for y in {w[1] for w in grp}:
        A=[n for n in ARC if (SRC[n]==y if y[0]=='S' else (SRC[n][0]=='T' and 'R>'+DST[n]==y)) and n not in TA and ('F',n) in s.ix]
        s.row(0.,{**{('fa',y,t):1. for t in range(TT) if ('fa',y,t) in s.ix},**{('F',n):-1. for n in A}},0.); s.row(0.,{**{('na',y,t):1. for t in range(TT) if ('na',y,t) in s.ix},**{('N',n):-1. for n in A}},0.)
    if target_row(m) is not None: a=target_row(m); s.row(a,{**{('F',n):Fc[n] for n in ARC if ('F',n) in s.ix and Fc[n]},**{('N',n):Nc[n] for n in ARC if ('N',n) in s.ix and Nc[n]}},1e30)
    s.dropped=nd_; return s
TGT=[None]
def target_row(m): return TGT[0]
class Ext(dict):
    pass
BF={b:f for f,b in SW.items()}
def fixcut(c,m):
    a,r,b=c; assert b>=1e29; q_={}
    for j,v in r.items():
        if j in m.ix: q_[j]=q_.get(j,0.)+v; continue
        f=j if j in SW else BF[j]; assert v>=0; k=('F' if j in SW else 'N',NAME[f])
        if k in m.ix: q_[k]=max(q_.get(k,0.),v)
    return a,q_,b
def runc(tag,tl,seed,th,IN,TS,must,target,rows,rounds=12,quiet=False,KN=(5,7,10,8,14,17),lponly=False,**o):
    t0=time.time(); TGT[0]=target; full=iph._orig(IN,set(),must,None,rows,KN=None); offs(full); full.rows+=pickle.load(open(OUT+os.environ['TCUTS'],'rb')) if 'TCUTS' in os.environ else []; m=shrink(full,TS)
    KA=set(allk(m)); nb=len(m.rows); pool=[]; KF=OUT+'fdkeys.pkl'; keys=dict.fromkeys(pickle.load(open(KF,'rb'))) if os.path.exists(KF) else {}; keys={k:1 for k in keys if k[0] in IN and k[0] in TS}; pv=1e9; st=0; ext={}; k0=len(m.ub)
    for f in SW:
        if f not in m.ix: ext[f]=k0+len(ext); ext[SW[f]]=k0+len(ext)
    ix=dict(m.ix); ix.update(ext)
    for k in range(rounds):
        m.rows=m.rows[:nb]+pool; r=m.solve(900,lp=True)
        if r[3] is None or r[0]!='Optimal': return r[0],None,-1e30,0,'LP',time.time()-t0,None,m
        x=np.concatenate([r[3],np.zeros(len(ext))])
        for n in ARC:
            f=arc[n][min(arc[n])]
            if f in ext and ('F',n) in m.ix: x[ext[f]]=r[3][m.ix['F',n]]; x[ext[SW[f]]]=r[3][m.ix['N',n]]
        new=[]; 
        for c in separate(x,{j:i for j,i in ix.items() if not(isinstance(j,tuple) and j[0]=='u' and len(j)==4 and j[1] not in TS)},m.off):
            ky=KEY.get(id(c)); d=fixcut(c,m); pool.append(d); new.append(d)
            if ky: keys[ky]=1
        st=st+1 if pv-r[1]<1e-4 else 0; pv=r[1]
        if not new or st>2: break
    ex=[]
    for z,d,al,be,rs in keys:
        for t in range(TT):
            if arc['T%d>%s'%(z,d)].get(t) is None: continue
            ex.append(fixcut(mkcut(z,d,t,al,be,m.off) if rs is None else rcut(z,d,t,al,be,rs,m.off),m))
    m.rows=m.rows[:nb]+ex; phs=os.environ.get('PH','')
    for p in [p for p in phs.split(',') if p]:
        if p[0]=='t':
            import tph; z,G_=p[1:].split(':'); tph.addtime(m,int(z),[float(v) for v in G_.split('/')] if '/' in G_ else [j/int(G_) for j in range(int(G_)+1)],KN); continue
        z,K,G_=p.split(':'); pts=G_[0]=='p'; G_=int(G_.strip('p')); g_l=[j/G_ for j in range(G_+1)]; addphase(m,int(z),int(K),('p',g_l) if pts else g_l,KN)
    if EXT[0] is not None: EXT[0](m)
    if not quiet: print(tag,'LP %.6f'%pv,'rounds',k+1,'cuts',len(ex),'columns',len(m.ub),'integer',sum(1 for i,u in zip(m.it,m.ub) if i and u>0),'rows',len(m.rows),'%.0fs'%(time.time()-t0),flush=True)
    r=m.solve(tl,seed,th,log=OUT+'core_%s.log'%tag,**o)
    if r[3] is not None:      # first-delivery cuts that the plan breaks: kept in a file for the next runs
        x=np.concatenate([r[3],np.zeros(len(ext)+len(m.ub)-k0)]); ix=dict(m.ix); e_=len(m.ub)
        for f in ext: ix[f]=e_; e_+=1
        x=np.concatenate([r[3],np.zeros(len(ext))])
        for n in ARC:
            f=arc[n][min(arc[n])]
            if f in ext and ('F',n) in m.ix: x[ix[f]]=r[3][m.ix['F',n]]; x[ix[SW[f]]]=r[3][m.ix['N',n]]
        nk=[]
        for c in separate(x,{j:i for j,i in ix.items() if not(isinstance(j,tuple) and j[0]=='u' and len(j)==4 and j[1] not in TS)},m.off):
            ky=KEY.get(id(c))
            if ky and ky not in keys and ky not in nk: nk.append(ky)
        old=pickle.load(open(KF,'rb')) if os.path.exists(KF) else []; old+=[k for k in nk if k not in old]; pickle.dump(old,open(KF+'.%d'%os.getpid(),'wb')); os.replace(KF+'.%d'%os.getpid(),KF); NEWK[0]=0 if all('t%d:'%z in phs for z in TS) else len(nk); np.save(OUT+'core_%s.npy'%tag,np.array([r[3][m.ix[j]] if j in m.ix else 0. for j in keep])); open(OUT+'core_%s.txt'%tag,'w').write(plan(m,r[3])+'\n'); print('   first-delivery cuts broken by the plan:',len(nk),flush=True)
    return r[0],(r[1] if r[3] is not None else None),r[2],m.h.getInfo().mip_node_count,'MIP',time.time()-t0,r[3],m
def allk(m): return m.ix.keys()
EXT=[None]; NEWK=[0]
def timeplan(m,x,zs):
    for z in zs:
        T='T%d'%z; o=[]
        for t in range(TT):
            w=[(n,round(float(x[m.ix[arc[n][t]]]),3)) for n in ARC if (SRC[n]==T or DST[n]==T) and t in arc[n] and arc[n][t] in m.ix and x[m.ix[arc[n][t]]]>1e-6]
            if w: o.append('%d:%s'%(t,'+'.join('%s %.3g'%q_ for q_ in w)))
        print('   ',T,' '.join(o))
if __name__=='__main__':
    a=sys.argv; sset=lambda s:set(range(NT)) if s=='all' else {int(v) for v in s.split(',') if v!='-'}; mk=lambda s:[{(int(z),d) for d in DD if (int(z),d) in VV} for z in s.split(',') if z and z!='-']
    IN,TS=sset(a[5]),sset(a[6]); T0=time.time(); r=None
    while r is None or (r[6] is not None and NEWK[0] and time.time()-T0<float(a[2])):
      NEWK[0]=0; r=runc(a[1],max(20.,float(a[2])-(time.time()-T0)),int(a[3]),int(a[4]),IN,TS,mk(a[7])+mk(os.environ.get('MUST2','')),None if a[8]=='-' else float(a[8]),[parse(s) for s in a[9:]])
    print('CORE PH',os.environ.get('PH','-'),' '.join(a[1:]),'->',r[0],'value',r[1],'bound %.6f'%r[2],'nodes',r[3],r[4],'%.0fs'%r[5],flush=True)
    if r[6] is not None: print(plan(r[7],r[6])); timeplan(r[7],r[6],sorted(TS)); np.save(OUT+'core_%s.npy'%a[1],np.array([r[6][r[7].ix[j]] if j in r[7].ix else 0. for j in keep]))
