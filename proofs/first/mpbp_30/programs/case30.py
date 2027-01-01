"""proof by a tree over yes/no questions about the first tank layer (mpbp cases with several tank layers and limits on several qualities).
Questions: E q b  'tank b ever sends out a mixture above the limit of quality q' (a transfer out of b while its content is above the limit);  R q b t  'it does so in period t' (asked only after E = yes);  Y b t  'tank b is filled in period t'.
Order: E for the tanks and qualities of ORDER, then E for the other first-layer tanks, each followed by its R if the answer is yes (first layer: one common R for all periods after the last supply, when the quality of the content does not change any more); then the same (E, R) for the second tank layer and the qualities still possible there; then Y of the first layer, then Y of the tanks DEEP further down.
One tree for every number T of transfers (first and last range open).  A node = T + the answers so far, solved by the escape model with the quality thresholds; 'Cutoff' (nothing above CUT) or 'Infeasible' closes it, otherwise both answers to the next question follow.
A quality limit above which no first-layer tank ever sends anything cannot be exceeded further down (mixtures of good contents are good), so its thresholds there are left out.
The threshold variable of a tank that was never filled is 0 (canonical choice).
python work/case30.py NN TAG CUT T0 T1    env SEED TL ('60' or '40,60,90': by the number of answers, the last for all deeper ones) ORDER ('0.5,0.6,1.6,1.5') DEEP ('10,8') DOWN (thresholds of the lower layers per quality, separated by |) HINT (state file of an earlier run: starts from its closed nodes) FIRST LOW HIGH
runs/k_ca_NN_TAG.txt number of processes, runs/ca_stop_NN_TAG stops, state runs/ca_NN_TAG.jsonl (append only; the same command continues)"""
import sys,os,json,time; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from cls import *
import esc30
_cm={}
def getcm(n):
    if n not in _cm: _cm[n]=CM('mpbp_'+n)
    return _cm[n]
def info(cm):
    La=layers(cm); B1=[b for b in cm.B if La[b]==0]; E=earliest(cm); Lt=latest(cm); FT={b:[t for t in range(E[b],cm.T) if any(a[2]==b and a[3]==t and a[6]>0 and (a[1] not in cm.S or cm.D.sup[a[1],t]>0) for a in cm.arcs)] for b in cm.B}
    lim=[min(u for u in U if u<max(qs)) for qs,U in quals(cm)]; return B1,FT,lim,Lt
def questions(cm,order,deep,ans):
    """questions answered by ans (a string of 0 and 1) and the question that follows (None = none left)"""
    B1,FT,lim,Lt=info(cm); La=layers(cm); O=[tuple(map(int,v.split('.'))) for v in order.split(',')]; OT={b:sorted({a[3] for a in cm.arcs if a[1]==b and a[6]>0 and a[3]>min(FT[b]) and (a[2] not in cm.B or a[3]<=Lt[a[2]])}) for b in cm.B}
    def go():
        act=list(range(len(lim)))
        for l in range(max(La.values())):
            K=[(q,b) for q,b in O if La[b]==l and q in act]; K+=[(q,b) for q in act for b in sorted(cm.B) if La[b]==l and (q,b) not in K]; yes=[]
            for q,b in K:
                a=yield ('E',q,b)
                if a=='1':
                    yes.append((q,b)); L=[t for t in OT[b] if t<=max(FT[b])]
                    if b in B1: L=L[::-1]; L=L[:1]+[max(FT[b])+1]+L[1:]
                    else: L=OT[b]
                    for t in L: yield ('R',q,b,t)
            act=[q for q in act if any(q_==q for q_,b in yes)]
        for b in list(dict.fromkeys([b for q,b in O if b in B1]+B1))+deep:
            for t in FT[b]:
                if t<=Lt[b]: yield ('Y',b,t)
    g=go(); out=[]
    try:
        k=next(g)
        for c in ans: out.append((k,c)); k=g.send(c)
        return out,k
    except StopIteration: return out,None
def refs(cm,j):
    """reference plan j (work/refs_NN.json: lists of [from,to,period]) as indices of transfers"""
    import json; L=json.load(open('work/refs_%s.json'%cm.P.name[5:]))[j]; S={tuple(a) for a in L}; I=[i for i,a in enumerate(cm.arcs) if a[1:4] in S]; assert len(I)==len(S)==len(L); return I
def fixer(cm,A,dropq=()):
    B1,FT,lim,Lt=info(cm)
    def fix(m):
        import tri; S3=tri.tanks(cm)
        if S3 and not dropq: tri.add(m,cm,only=S3)          # amounts of the three sources >= 0 for single tanks
        W={(q,b,t):w for (q,b,t,v),w in m.thr.items() if abs(v-lim[q])<1e-9}
        for (q,b,t),w in W.items(): m.row([(w,1)]+[(m.y[b,s],-1) for s in FT[b] if s<=t],-inf,0)
        one=lambda v:m.row([(v,1)],1,inf); Q=quals(cm)
        def good(q,i,w):      # transfer i carries nothing above the limit: on/off row and the same for its flow
            m.row([(m.z[i],1),(w,1)],-inf,1); m.row([(m.Qf[q][i],1),(m.f[i],-(lim[q]-min(Q[q][0])))],-inf,1e-5)
        for k,c in A:          # 'impossible' below means: the content can never be above the limit; the threshold at the limit must be in the model for that
            if k[0] in 'ER': assert any(q_==k[1] and b_==k[2] for q_,b_,t_ in W),('no threshold at the limit',k)
            if k[0]=='E':
                q,b=k[1:]; L=[(i,W[q,b,t-1]) for (b_,t),I in m.OUT.items() if b_==b for i in I if (q,b,t-1) in W]
                if c=='0':
                    for i,w in L: good(q,i,w)
                else:
                    R=[]
                    for i,w in L: x=m.var(0,1); m.row([(x,1),(m.z[i],-1)],-inf,0); m.row([(x,1),(w,-1)],-inf,0); R.append((x,1))
                    m.row(R,1,inf) if R else m.row([(m.var(0,0),1)],1,inf)
            elif k[0]=='R':
                q,b,t=k[1:]
                if len(k)==4 and t>max(FT[b]) and b in B1:      # after the last supply the content of a first-layer tank keeps its quality: one question for all later periods
                    t=max(FT[b])+1; I=[i for (b_,t_),J in m.OUT.items() if b_==b and t_>=t for i in J]; w=W.get((q,b,t-1))
                    if c=='0':
                        for t_ in range(t,cm.T):
                            for i in m.OUT.get((b,t_),[]):
                                if (q,b,t_-1) in W: good(q,i,W[q,b,t_-1])
                    elif not I or w is None: m.row([(m.var(0,0),1)],1,inf)
                    else: one(w); m.row([(m.z[i],1) for i in I],1,inf)
                    continue
                I=m.OUT.get((b,t),[]); w=W.get((q,b,t-1))
                if c=='0':
                    if w is not None:
                        for i in I: good(q,i,w)
                elif not I or w is None: m.row([(m.var(0,0),1)],1,inf)          # impossible
                else: one(w); m.row([(m.z[i],1) for i in I],1,inf)
            elif k[0]=='D':          # D.j.k: the plan uses at least k of the transfers of the reference plan j
                L=[(m.z[i],1) for i in refs(cm,k[1])]
                if c=='0': m.row(L,-inf,k[2]-1)
                else: m.row(L,k[2],inf)
            elif k[0]=='Z':          # supply s of period t goes (partly) to tank b
                i=[i for i in m.IN.get((k[3],k[2]),[]) if cm.arcs[i][1]==k[1]]
                if c=='0':
                    for j in i: m.u[m.z[j]]=0.
                elif not i: m.row([(m.var(0,0),1)],1,inf)
                else: one(m.z[i[0]])
            else:
                y=m.y[k[1:]]
                if c=='0': m.u[y]=0.
                else: one(y); m.row([(m.z[i],1) for i in m.IN[k[1:]]],1,inf)
        if os.environ.get('FEN'):          # valid inequalities of the single first-layer tanks (work/fenchel.py)
            import fenchel; fenchel.add(m,cm,os.environ['FEN'])
        if os.environ.get('TRI','0') in '12' and m.QI:          # source amounts >= 0 (work/tri.py)
            import tri; tri.add(m,cm,os.environ['TRI']=='2')
        if os.environ.get('NODROP')!='1': m.dropped=drop(m,cm,A,dropq)
    return fix
def drop(m,cm,A,dropq=()):
    """leaves out every row with a quality that cannot be exceeded any more: no tank of layer l sends out anything above limit q (answers E = no), so the contents of all layers below l respect it by themselves.  Fewer rows = still a relaxation"""
    La=layers(cm); never={k[1:] for k,c in A if k[0]=='E' and c=='0'}; kill=set()
    for q in m.QI:
        l=[l for l in range(max(La.values())) if all((q,b) in never for b in cm.B if La[b]==l)]
        if not l: continue
        l=min(l); low={b for b in cm.B if La[b]>l}
        for (b,t),v in m.QI[q].items():
            if b in low: kill.add(v)
        for i,v in m.Qf[q].items():
            if cm.arcs[i][1] in low: kill.add(v); kill|=set(m.fk[q][i].values())
        for (b,t),L in m.cell[q].items():
            if b in low: kill|=set(L)
        for (q_,b,t,v),w in m.thr.items():
            if q_==q and b in low: kill.add(w)
    for q in dropq:          # a whole quality left out
        kill|=set(m.QI[q].values())|set(m.Qf[q].values())|{w for k,w in m.thr.items() if k[0]==q}
        for i in m.fk[q]: kill|=set(m.fk[q][i].values())
        for L in m.cell[q].values(): kill|=set(L)
    if not kill: return 0
    if hasattr(m,'src'): m.src=[k for r,k in enumerate(m.src) if not kill.intersection(m.ix[m.st[r]:m.st[r+1]])]          # only for work/rowfam.py
    st=[0]; ix=[]; v=[]; rl=[]; ru=[]; n=0
    for r in range(len(m.rl)):
        a,b=m.st[r],m.st[r+1]
        if kill.intersection(m.ix[a:b]): n+=1; continue
        ix+=m.ix[a:b]; v+=m.v[a:b]; st.append(len(ix)); rl.append(m.rl[r]); ru.append(m.ru[r])
    for j in kill: assert m.c[j]==0; m.l[j]=m.u[j]=0.
    m.st,m.ix,m.v,m.rl,m.ru=st,ix,v,rl,ru; return n
def spec(cm,A,down):
    never={k[1:] for k,c in A if k[0]=='E' and c=='0'}; B1,FT,lim,Lt=info(cm); return '/'.join('mL;;' if all((q,b) in never for b in B1) else down[q] for q in range(len(lim)))
def solve(n,cut,T,ans,order,deep,down,tl,seed,tag,extra=(),verbose=False):
    cm=getcm(n); A,k=questions(cm,order,deep,ans); sp=spec(cm,A,down); r=esc30.solve(cm,sp,cut,['T:%d:%d'%tuple(T)]+list(extra),tl,seed,tag,verbose,fixf=fixer(cm,A),opts=(('objective_target',cut+.05),)); r.pop('cols'); r.pop('rows'); r.update(seed=seed,spec=sp); return r
def ini(): os.nice(3)
CL=('Cutoff','Infeasible')
def main(a):
    n,tag,cut,T0,T1=a[0],a[1],float(a[2]),int(a[3]),int(a[4]); G=lambda k,d:os.environ.get(k,d); seed=int(G('SEED','1')); TL=[float(v) for v in G('TL','60').split(',')]; order=G('ORDER','0.5,0.6,1.6,1.5'); deep=[int(v) for v in G('DEEP','10,8').split(',') if v]; down=G('DOWN','mL;m3.45,3.7;|mL;mL;').split('|'); first=[int(v) for v in G('FIRST','').split(',') if v]; hint=G('HINT','')
    fn='runs/ca_%s_%s.jsonl'%(n,tag); head=dict(n=n,cut=cut,grid=[T0,T1],order=order,deep=deep,down=down); R={}; cm=getcm(n); TT=([[0,T0-1]] if G('LOW','1')=='1' else [])+[[t,t] for t in range(T0,T1+1)]+([[T1+1,999]] if G('HIGH','1')=='1' else [])
    if os.path.exists(fn):
        L=[json.loads(l) for l in open(fn)]; assert L[0]==head,L[0]; out=open(fn,'a')
        for r in L[1:]: R[r['T'][0],r['ans']]=r
    else: out=open(fn,'w'); out.write(json.dumps(head)+'\n'); out.flush()
    H=set()
    if hint:
        L=[json.loads(l) for l in open(hint)]; assert {k:L[0][k] for k in('n','order','deep')}=={k:head[k] for k in('n','order','deep')}; H={(r['T'][0],r['ans']) for r in L[1:] if r['st'] in CL}
        H={(t,s) for t,s in H if not any((t,s[:k]) in H for k in range(len(s)))}
    par={(t,s[:k]) for t,s in H for k in range(len(s))}; od={t:i for i,t in enumerate(first)}; todo=[]; cnt=0; cpu=0.; nopen=0
    def node(T,ans):
        nonlocal cnt,nopen
        st=[ans]
        while st:
            s=st.pop(); r=R.get((T[0],s))
            if r is None and (T[0],s) not in par: cnt+=1; todo.append((od.get(T[0],50),-len(s),cnt,T,s)); continue
            if r is not None and r['st'] in CL: continue
            if questions(cm,order,deep,s)[1] is None: nopen+=1; print('OPEN',T,s,r and (r['st'],r['obj'],r['ub'],r['plan']),flush=True); continue
            st+=[s+'0',s+'1']
    for T in TT: node(T,'')
    run={}; last=0; ex=ProcessPoolExecutor(6,initializer=ini); print(time.strftime('%H:%M'),'start, known',len(R),'to do',len(todo),flush=True)
    while todo or run:
        try: P=int(open('runs/k_ca_%s_%s.txt'%(n,tag)).read())
        except Exception: P=1
        if os.path.exists('runs/ca_stop_%s_%s'%(n,tag)): P=0
        if P==0 and not run: print('stopped'); return
        todo.sort()
        while len(run)<P and todo:
            _,_,_,T,s=todo.pop(0); sd=seed+len(R)+len(run); run[ex.submit(solve,n,cut,T,s,order,deep,down,TL[min(len(s),len(TL)-1)],sd,'ca%s_%d'%(tag,sd))]=(T,s)
        done,_=wait(list(run),timeout=10,return_when=FIRST_COMPLETED)
        for fu in done:
            T,s=run.pop(fu); r=fu.result(); r.update(T=T,ans=s); R[T[0],s]=r; cpu+=r['t']; out.write(json.dumps(r)+'\n'); out.flush(); node(T,s)
        if time.time()-last>60: last=time.time(); print(time.strftime('%H:%M'),'to do',len(todo),'running',[(v[0][0],v[1]) for v in run.values()],'solved',len(R),'closed',sum(r['st'] in CL for r in R.values()),'cpu %.2f h'%(cpu/3600),'open',nopen,flush=True)
    print('FINISHED' if not nopen else 'FINISHED WITH OPEN PARTS',n,tag,'solves',len(R),'closed',sum(r['st'] in CL for r in R.values()),'open',nopen,'cpu this run %.2f h'%(cpu/3600),flush=True)
if __name__=='__main__': main(sys.argv[1:])
