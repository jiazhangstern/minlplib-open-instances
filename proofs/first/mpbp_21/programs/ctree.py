"""proof by a tree of yes/no questions (mpbp cases with several tank layers).  A node = a range of the number T of transfers + answered questions (work/case30.py explains the questions E, R, Y, Z and the rows that follow from the answers).
Work at a node: escape model with target CUT and quality thresholds of level lev; 'Cutoff' with bound <= CUT+.02 or 'Infeasible' closes the node.  Otherwise
 - the root (no answers yet) is solved in the small model without any quality;
 - all E/R questions are answered and a relaxed plan above CUT was found: thresholds of single tanks that exclude it are determined ('next', work/adapt.py) and the node is solved again with them (field vv);
 - before the solve, every filling and transfer is excluded (or fixed) whose other side has a linear bound of at most CUT (work/probe.py; field fx, handed down to the sub-parts);
 - else the node is split by one question: first the questions E and R for the qualities and first-layer tanks of ORDER, then the filling question Y (or supply question Z) with the best bounds of both answers in the small linear program without quality (product of the two gains, work/strong2.py).
   A part whose small linear bound is more than 70 above CUT and has moved by less than 15 since the last solve above it is not solved but split at once ('Skip', at most 4 in a row), if that solve explored less than the share SKS (30 percent) of its tree.
   Once all E/R questions are answered a solve goes on (at most LONG seconds) as long as the explored share of the solver's tree grows fast enough (EST: seconds:share).
   If no question lowers the bound on both sides, the solver first gets LONG seconds (without the second quality, after a relaxed plan with it; stops when its explored share is too small); after that the most undecided filling is asked.
Both answers of the question stored in the node ('ask') must be closed: work/covct.py checks that.
python work/ctree.py NN TAG CUT T0 T1     env SEED TL ('8,90': while E/R questions remain and one was answered yes, stop there unless the bound is within NEAR of the target; all others) SCHED ('60:35,120:18': stop after 60 s if the bound is more than 35 above the target, ...) TMAX ORDER LEVELS (threshold sets, levels separated by #, qualities by |) CAND (tanks for the Y questions) FIRST LOW HIGH FEN (file of valid inequalities, work/fenchel.py) HINT (state file: its splits are taken over without solving the split nodes again, other seeds)
runs/k_ct_NN_TAG.txt number of processes, runs/ct_stop_NN_TAG stops, state runs/ct_NN_TAG.jsonl (append only; the same command continues)"""
import sys,os,json,time; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from cls import *
import cls, esc30, fenchel, probe, case30 as C
from fix30 import fixval
LEV='m3,3.45,3.85;mL;|mL;mL;#m3,3.2,3.45,3.7,3.85,4;m3,3.45,3.7;|m3,3.83;mL;#m2.6,3,3.2,3.45,3.6,3.8,3.9,4;m2.6,3,3.3,3.45,3.6,3.8,4;m3,3.45|m2.4,3,3.5,3.83,4.1;m2.4,3,3.5,3.83,4.1;m3,3.83'
HO=tuple((v.split(':')[0],__import__('ast').literal_eval(v.split(':')[1])) for v in os.environ.get('HO','').split() if v)          # further solver options (second pass: mip_allow_restart:True)
CL=('Cutoff','Infeasible'); NEAR=float(os.environ.get('NEAR','60')); SCH=[tuple(map(float,v.split(':'))) for v in os.environ.get('SCHED','60:35,120:18,200:8').split(',')]
def parse(p): return [((k[0],)+tuple(map(int,k[2:].split('.'))),c) for k,c in (v.split('=') for v in p.split())]
def name(k): return '.'.join(map(str,k))
def static(cm,A,order):
    """next question E or R about the first layer, None if all are answered"""
    B1,FT,lim,Lt=C.info(cm); O=[tuple(map(int,v.split('.'))) for v in order.split(',') if v.strip()]; D=dict(A)
    for q,b in O:
        k=('E',q,b)
        if k not in D: return k
        if D[k]=='1':
            L=list(range(max(FT[b]),min(FT[b]),-1)); L=L[:1]+[max(FT[b])+1]+L[1:]; R=[('R',q,b,t) for t in L]
            for r in R:
                if r not in D: return r
    return None
def strong(cm,T,A,cut,cand):
    """question Y or Z with the best product of the two gains in the small linear program without quality"""
    P_=[k[2:] for k,c in A if k[0]=='R' and c=='1']; A=[q for q in A if q[0][0] in 'YZD']; m=esc30.model(cm,'0',['T:%d:%d'%tuple(T)]); m.thr={}; m.QI={}; C.fixer(cm,A)(m); Ts=C.info(cm)[1]
    for b,t in P_:        # a transfer out of b in period t (any period from t on after the last supply): not filled then
        late=t>max(Ts[b]); m.row([(m.z[i],1) for (b_,t_),J in m.OUT.items() if b_==b and (t_==t or late and t_>t) for i in J],1,inf)
        if not late and (b,t) in m.y: m.u[m.y[b,t]]=0.
    h=m.model(True); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); D=dict(A); B1,FT,lim,Lt=C.info(cm)
    def val():
        h.run(); s=h.modelStatusToString(h.getModelStatus()); return max(cut,h.getInfo().objective_function_value) if s=='Optimal' else cut
    base=val(); K=[]
    for b in cand:
        for t in FT[b]:
            if (b,t) in m.y and m.u[m.y[b,t]]>0 and ('Y',b,t) not in D: K.append((('Y',b,t),m.y[b,t]))
    for i in m.keep:
        a=cm.arcs[i]
        if a[1] in cm.S and ('Z',a[1],a[3],a[2]) not in D and m.u[m.z[i]]>0: K.append((('Z',a[1],a[3],a[2]),m.z[i]))
    best=None
    for k,v in K:
        g=[]
        for c in (0.,1.): h.changeColBounds(v,c,c); g.append(max(0.,base-val())); h.changeColBounds(v,0.,1.)
        s=(g[0]+.5)*(g[1]+.5)
        if max(g)>1e-6 and (best is None or s>best[0]): best=(s,k,[round(base-x,1) for x in g])
    if best: return best[1],best[2],round(base,1)
    fr=[k for k,v in K]; return (fr[0] if fr else None),None,round(base,1)
_cm={}
def vvd(s):
    """'0.5:3.458,3.652;0.6:2.712' -> thresholds of single tanks {(q,b): [..]}"""
    return {tuple(map(int,w.split(':')[0].split('.'))):[float(v) for v in w.split(':')[1].split(',')] for w in s.split(';')} if s else {}
def vvs(D): return ';'.join('%d.%d:%s'%(*k,','.join('%g'%v for v in sorted(D[k]))) for k in sorted(D) if D[k])
def merge(*L):
    D={}
    for d in L:
        for k,v in d.items(): D.setdefault(k,set()).update(v)
    return D
def near(cm,A,D,T,cut,fx,vv,z0,dist,tl,seed,tag):
    """relaxed plans above the target that differ from the on/off plan z0 in at most dist transfers (short solves inside the part): thresholds of single tanks against every one found, until none is left or the time is over.  Only collects thresholds, proves nothing"""
    import adapt
    t0=time.time(); sp='/'.join(D); cnt=0; st='time'; on=set(np.flatnonzero(np.array(z0)>.5).tolist())
    while time.time()-t0<tl:
        def fix(m): C.fixer(cm,A)(m); probe.fix(m,fx); m.row([(m.z[i],-1. if i in on else 1.) for i in m.keep],-inf,dist-len(on))
        cm.VV=vvd(vv)
        try: r=esc30.solve(cm,C.spec(cm,A,D),cut,['T:%d:%d'%tuple(T)],max(10.,tl-(time.time()-t0)),seed+cnt,tag+'n',fixf=fix,opts=(('objective_target',cut+.05),)+HO)
        finally: cm.VV={}
        st=r['st']
        if not r['plan']: break
        z=np.load(r['plan'])['z']; cnt+=1; ub=cut+1
        for x in ({},{(9,b):[2.] for b in cm.B}):
            if ub>cut: ub,V2,_=adapt.adapt(cm,z,sp,cut,60,merge(vvd(vv),x),tl=60.,tr=False)
        if ub>cut: st='not excluded'; break
        vv=vvs(adapt.reduce(cm,z,sp,cut,V2,False,keep=vvd(vv),tl=40.))
    return vv,[cnt,st,round(time.time()-t0)]
def job(n,cut,T,p,vv,order,levels,tl,tlong,pool,seed,tag,sk=None,pre=''):
    import adapt
    tmax=float(os.environ.get('TMAX','300')); LT=float(os.environ.get('LONG','900'))
    if n not in _cm: _cm[n]=CM('mpbp_'+n)
    cm=_cm[n]; A=parse(p); D=levels[0].split('|'); t0=time.time(); free=p=='' and bool(order.strip()); full=vv[:1]=='F'; vv=vv.lstrip('F')      # the root is tried without any quality; F: the plan of the last attempt needs both qualities
    k=static(cm,A,order); q=None; fx=[]
    if not k and (p or not order.strip()): fx,b_,G_=probe.probe(cm,T,A,cut,pre=probe.unpack(pre)); (q1,q2),q3=probe.question(cm,G_,b_,cut); q=(q1,q2,b_,None,q3)
    tp=round(time.time()-t0,1); long=q is not None and q[0] is None and q[2]>cut+1e-6; two=len(C.info(cm)[2])>1
    if long and not vv:          # thresholds of single tanks found elsewhere, but not in the lower layers for a quality that cannot be exceeded there any more
        s_=C.spec(cm,A,D).split('/'); La_=layers(cm); vv=vvs({(q_,b_):v for (q_,b_),v in vvd(pool).items() if q_>=8 or La_[b_]==0 or s_[q_]==D[q_]})
    if q and os.environ.get('MCT') and two: vv=vvs(merge(vvd(vv),vvd(os.environ['MCT'])))          # McCormick rows for the tanks where relaxed plans hide the worse share in the rest of the content (keys 8.tank)
    LQ=os.environ.get('LPQ')=='1'; aq=None          # LPQ=1: the question after a solve without an end comes from the linear program WITH quality (probe.askq)
    if LQ and sk and q and q[2]>cut+1e-6 and sk[2]<float(os.environ.get('SKS','.3')) and (len(sk)<4 or sk[1]<4):          # the last solve above did not finish
        aq=probe.askq(cm,T,A,D,vvd(vv),fx,cut); bq=aq[0]; fx=fx+([] if os.environ.get('NOQX')=='1' else aq[3])
        if aq[1] and bq>cut+35 and (len(sk)<4 or sk[0]-bq<18) and (len(sk)<4 or sk[1]<2 or bq-max(aq[2])>=2.):          # hardly anything gained since then: straight on to the next question (an old record without this bound: always)
            r=dict(st='Skip',obj=cut,ub=round(bq,4),nodes=0,t=0.,plan=None,T=T,p=p,lev=0,seed=seed,gain=aq[2],lp=round(q[2],1),ask=name(aq[1]),tt=round(time.time()-t0,1),sk=[sk[0],sk[1]+1,sk[2],'q'] if len(sk)>3 else [round(bq,1),1,sk[2],'q'],lpq=round(bq,2)); r['fx']=probe.pack(fx)
            if vv: r['vv']=vv
            return r
    elif sk and q and q[0] and q[2]>cut+70 and sk[0]-q[2]<15 and sk[1]<4 and sk[2]<float(os.environ.get('SKS','.3')):          # far above the target and the small linear bound has hardly moved since the last solve above: straight on to the next question
        r=dict(st='Skip',obj=cut,ub=round(q[2],4),nodes=0,t=0.,plan=None,T=T,p=p,lev=0,seed=seed,gain=q[1],lp=round(q[2],1),ask=name(q[0]),tt=round(time.time()-t0,1),sk=[sk[0],sk[1]+1,sk[2]])
        if vv: r['vv']=vv
        if fx: r['fx']=probe.pack(fx)
        return r
    def fixall(dq):
        g=C.fixer(cm,A,dq)
        def f(m): g(m); probe.fix(m,fx)
        return f
    def go(dq,**w):
        cm.VV=vvd(vv); cls.SLACK=os.environ.get('SLK')=='1'          # SLK=1: at most T transfers at the fixed cost of T (cls.py), only for the solver, not for the exclusions
        try: return esc30.solve(cm,'0' if free else C.spec(cm,A,D),cut,['T:%d:%d'%tuple(T)],LT if q else tmax,seed,tag,fixf=(lambda m:os.environ.get('FEN') and fenchel.add(m,cm,os.environ['FEN'])) if free else fixall(dq),opts=(('objective_target',cut+.05),)+((('mip_heuristic_effort',0.),) if q else ())+HO,**w)
        finally: cm.VV={}; cls.SLACK=False
    cz=lambda z: cut-float(cm.cb[0])*max(0,T[1]-int(sum(v>.5 for v in z))) if os.environ.get('SLK')=='1' and T[0]==T[1] else cut          # the target for a relaxed plan with fewer than T transfers, which paid for T
    sp='/'.join(D); val=None; est=[tuple(map(float,v.split(':'))) for v in os.environ.get('EST','200:0.02,300:0.1,600:0.4,1200:0.7').split(',')]
    if long and two and not full:          # no question helps on both sides: the solver works the node through, first without the second quality
        r=go((1,),est=est); r['dropq']=1
        if r['plan']:
            z=np.load(r['plan'])['z']; m,h,s=adapt.sol(cm,z,sp,vvd(vv),False); val=-1. if s=='Infeasible' else h.getInfo().mip_dual_bound
            if val<=cz(z): t1=r['t']; r=go((),est=est); r['t0']=t1; full=True; val=None
    elif q: r=go((),est=est,sched=[(60.,130.)])          # with the exclusions: as long as the explored share of the solver's tree keeps growing
    else: r=go((),sched=SCH if tl==tlong else [(tl,NEAR)]+SCH)
    r.pop('cols'); r.pop('rows'); r.update(T=T,p=p,lev=0,seed=seed); r['mc']=int(os.environ['MC'])          # with (1) or without (0) McCormick rows; without: about half the time, more thresholds of single tanks
    if os.environ.get('SLK')=='1' and T[0]==T[1]: r['slk']=1
    if vv: r['vv']=vv
    if free: r['free']=1
    if long: r['long']=1
    if fx: r['fx']=probe.pack(fx); r['tp']=tp
    if r['st'] in CL and not (r['st']=='Cutoff' and r['ub']>cut+.02): return r
    if r['plan'] and k is None:          # thresholds of single tanks that exclude the relaxed plan (work/adapt.py)
        z=np.load(r['plan'])['z']; cu=cz(z); AM=float(os.environ.get('AMARG','0')); ub,V2,_=adapt.adapt(cm,z,sp,cu-AM,60,vvd(vv),tl=150.,tr=False); r['fine']=round(ub,2)          # AMARG: thresholds until the plan is that much below the target (its relatives then fall below it as well)
        if ub>cu and len(cm.S)==3 and two:          # not excluded by thresholds of the two qualities alone: with the amounts of the three sources (work/tri.py) for all tanks, then only for those that are needed
            ub,V2,_=adapt.adapt(cm,z,sp,cu,60,merge(vvd(vv),{(9,b):[2.] for b in cm.B}),tl=150.,tr=False); r['fine3']=round(ub,2)
            if cu<ub<cu+2.5:          # a plan next to the best one: thresholds closer together (.001), amounts of the sources without their McCormick rows
                ub,V2,_=adapt.adapt(cm,z,sp,cu,80,merge(vvd(vv),{(9,b):[1.] for b in cm.B}),tl=300.,tr=False,gap=.001,per=3); r['fine4']=round(ub,2)
        if ub<=cu: w=vvs(adapt.reduce(cm,z,sp,max(cu-AM,min(cu,ub+.01)),V2,False,keep=vvd(vv),tl=240. if 'fine4' in r else 60.)); w,r['near']=near(cm,A,D,T,cut,fx,w,z,int(os.environ.get('NDIST','6')),float(os.environ.get('NTL','0')),seed,tag) if p and float(os.environ.get('NTL','0')) else (w,None); r['next']=('F' if full else '')+w; r['tt']=round(time.time()-t0,1); return r
    if k is None:
        k,r['gain'],r['lp']=q[0] or q[4],q[1],round(q[2],1); r['sk']=[r['lp'],0,round(r.get('sh',0.),3)]
        if LQ:
            if aq is None: aq=probe.askq(cm,T,A,D,vvd(vv),fx,cut); fx=fx+([] if os.environ.get('NOQX')=='1' else aq[3]); r['fx']=probe.pack(fx)
            if aq[1]: k,r['gain'],r['lpq']=aq[1],aq[2],round(aq[0],2); r['sk']=[round(aq[0],1),0,round(r.get('sh',0.),3),'q']
    r['ask']=name(k) if k else None; r['tt']=round(time.time()-t0,1); return r
def ini(): os.nice(3)
def main(a):
    n,tag,cut,T0,T1=a[0],a[1],float(a[2]),int(a[3]),int(a[4]); G=lambda k,d:os.environ.get(k,d); seed=int(G('SEED','1')); TL=[float(v) for v in G('TL','8,90').split(',')]; order=G('ORDER','0.5,0.6,1.6,1.5'); levels=G('LEVELS',LEV).split('#'); cand=[int(v) for v in G('CAND','3,4,5,6,10,8,12').split(',')]; first=[int(v) for v in G('FIRST','').split(',') if v]; hint=G('HINT','')
    fn='runs/ct_%s_%s.jsonl'%(n,tag); head=dict(n=n,cut=cut,grid=[T0,T1],order=order,levels=levels,fen=os.path.basename(os.environ.get('FEN',''))); R={}; cm=CM('mpbp_'+n); TT=([[0,T0-1]] if G('LOW','1')=='1' else [])+[[t,t] for t in range(T0,T1+1)]+([[T1+1,999]] if G('HIGH','1')=='1' else [])
    if os.path.exists(fn):
        L=[json.loads(l) for l in open(fn)]; assert L[0]==head,L[0]; out=open(fn,'a')
        for r in L[1:]: R.setdefault((r['T'][0],r['p']),[]).append(r)
    else: out=open(fn,'w'); out.write(json.dumps(head)+'\n'); out.flush()
    import fcntl
    try: fcntl.flock(out,fcntl.LOCK_EX|fcntl.LOCK_NB)          # only one program per state file
    except OSError: print('state file in use by another program, stopped',flush=True); return
    H={}
    if hint:
        for r in [json.loads(l) for l in open(hint)][1:]:
            k=(r['T'][0],r['p'])
            if r['st'] in CL: H[k]=('closed',r.get('vv',''))
            elif r.get('ask') and H.get(k,('',))[0]!='closed': H[k]=('ask',r['ask'])
    od={t:i for i,t in enumerate(first)}; todo=[]; cnt=0; cpu=0.; nopen=0; ns=sum(map(len,R.values())); nc=sum(any(r['st'] in CL for r in L) for L in R.values())
    pool=merge(vvd(G('POOL0',''))); [pool.update(merge(pool,vvd(r['next'].lstrip('F')))) for L in R.values() for r in L if isinstance(r.get('next'),str)]; nop=lambda D:{k:v for k,v in D.items() if k[0]!=9}; pool=nop(pool)          # source rows are not handed to other parts
    hold=[(int(v.split('|')[0]),v.split('|')[1].strip()) for v in open(G('HOLD','')) if '|' in v] if G('HOLD','') else []          # parts left alone in this run (being solved separately)
    def node(T,p,lev=''):
        nonlocal cnt,nopen
        st=[(p,lev)]
        while st:
            p,lev=st.pop(); L=R.get((T[0],p),[])
            if any(T[0]==t_ and (p+' ').startswith(h_+' ') for t_,h_ in hold): nopen+=1; continue
            h=H.get((T[0],p))
            if any(r['st'] in CL for r in L): continue
            if not L:
                if h and h[0]=='ask': st+=[((p+' '+h[1]+'='+c).strip(),lev) for c in '10']; continue
                cnt+=1; todo.append((od.get(T[0],50),-p.count('='),cnt,T,p,h[1] if h else lev)); continue
            r=L[-1]
            if isinstance(r.get('next'),int): r=dict(r,next='')      # record of an older version of this program
            if 'next' in r: cnt+=1; todo.append((od.get(T[0],50),-p.count('='),cnt,T,p,r['next'])); continue
            if not r.get('ask'): nopen+=1; print('OPEN',T,p,r['st'],r['obj'],r['ub'],r['plan'],r.get('fine'),flush=True); continue
            st+=[((p+' '+r['ask']+'='+c).strip(),r['vv0'] if c=='0' and 'vv0' in r else r.get('vv','')) for c in '10']          # vv0: other thresholds for the answer no (question D: the reference plan is not in that part)
    for T in TT: node(T,G('ROOT',''))      # ROOT: only one part of the tree (for tests)
    def skp(T,p):          # small linear bound at the last solve above this part, number of parts skipped since
        L=R.get((T[0],' '.join(p.split()[:-1])),[]) if (T[0],p) not in R else []; return (lambda s:s and (s if len(s)>3 else (s+[0.])[:3]))(L[-1].get('sk') or ([L[-1]['lp'],0] if L[-1].get('lp') else None)) if L else None
    def fxp(T,p):          # exclusions known from the last solve of this part or of the part above
        for q in (p,' '.join(p.split()[:-1])):
            L=R.get((T[0],q),[]) if p else []
            if L and L[-1].get('fx'): return L[-1]['fx']
        return ''
    run={}; last=0; ex=ProcessPoolExecutor(6,initializer=ini); print(time.strftime('%H:%M'),'start, known',ns,'to do',len(todo),flush=True)
    while todo or run:
        try: P=int(open('runs/k_ct_%s_%s.txt'%(n,tag)).read())
        except Exception: P=1
        if os.path.exists('runs/ct_stop_%s_%s'%(n,tag)): P=0
        if P==0 and not run: print('stopped'); return
        todo.sort()
        while len(run)<P and todo:
            _,_,_,T,p,lev=todo.pop(0); ns+=1; run[ex.submit(job,n,cut,T,p,lev,order,levels,TL[0] if static(cm,parse(p),order) and '=1' in p else TL[-1],TL[-1],vvs(pool) if sum(map(len,pool.values()))<=int(G('POOL','14')) else '',seed+ns,'ct%s_%d'%(tag,seed+ns),skp(T,p),fxp(T,p))]=(T,p)
        done,_=wait(list(run),timeout=10,return_when=FIRST_COMPLETED)
        for fu in done:
            T,p=run.pop(fu); r=fu.result(); R.setdefault((T[0],p),[]).append(r); cpu+=r.get('tt',r['t']); nc+=r['st'] in CL; pool.update(nop(merge(pool,vvd(str(r.get('next','')).lstrip('F'))))); out.write(json.dumps(r)+'\n'); out.flush(); node(T,p)
        if time.time()-last>60: last=time.time(); print(time.strftime('%H:%M'),'to do',len(todo),'solved',ns-len(run),'closed',nc,'cpu %.2f h'%(cpu/3600),'open',nopen,'running',[(v[0][0],v[1].count('=')) for v in run.values()],flush=True)
    print('FINISHED' if not nopen else 'FINISHED WITH OPEN PARTS',n,tag,'solves',ns,'closed',nc,'open',nopen,'cpu this run %.2f h'%(cpu/3600),flush=True)
if __name__=='__main__': main(sys.argv[1:])
