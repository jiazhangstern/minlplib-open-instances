"""proof by delivery patterns.  A cell is a pair (T, S) (transfers up to the last supply, transfers from supplies; each range is completed by its rests).  In every cell the periods are decided one after the other:
bit 1 = tank b makes at least one delivery in the period, bit 0 = none.  A prefix of bits whose plain linear bound is below CUT-0.01 is closed ('pruned'); a complete pattern ('leaf') is solved as integer model with the
escape variable (escape.py).  Patterns with a common beginning are solved together as one group (limit TG seconds); a group that reaches the limit
is split into groups of at most a quarter of its patterns, a single pattern that reaches the limit TL by the patterns of the next tank of TANKS.  A leaf with a relaxed plan above CUT is solved again with the thresholds FINE (rows 'mc' always on).
python work/pgrid.py NN TAG V FINE CUT TANKS(4,3,7,2,5,6) T0 T1 S0 S1        env SEED, PROC file runs/k_pg_NN_TAG.txt, TL (seconds per leaf), REV=1 (periods from the last to the first), FIRST (order of T), TG (seconds per group), HINT (state file of a first pass, its successful groups give the starting split), STOP file runs/pg_stop_NN_TAG
state runs/pg_NN_TAG.jsonl (append only; the same command continues)"""
import sys,os,json,time; sys.path[:0]=['work','.']
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from escape import *
INF=999
def rng(lo,hi): return ([(0,lo-1)] if lo>0 else [])+[(k,k) for k in range(lo,hi+1)]+[(hi+1,INF)]
def deliv(cm,m,b):
    Z={}
    for i in m.z:
        a=cm.arcs[i]
        if a[1]==b: Z.setdefault(a[3],[]).append(m.z[i])
    return Z
def box(c): return ['T:%d:%d'%tuple(c[0]),'S:%d:%d'%tuple(c[1])]
def fix(cm,m,pats,rev):
    """pats: list of (tank, bits); bits belong to the periods of the tank in increasing (rev: decreasing) order"""
    for b,bits in pats:
        Z=deliv(cm,m,b); T=sorted(Z,reverse=rev); assert len(bits)<=len(T)
        for t,q in zip(T,bits):
            if q=='1': m.row([(v,1) for v in Z[t]],1,inf); m.u[m.y[b,t]]=0.
            else:
                for v in Z[t]: m.u[v]=0.
_cm={}
def getcm(n):
    if n not in _cm: _cm[n]=CM('mpbp_'+n)
    return _cm[n]
def enum(n,V,cut,cell,pats,b,rev):
    """all patterns of tank b in the cell under pats: (leaves, pruned) as lists of (bits, linear bound)"""
    t0=time.time(); cm=getcm(n); m=build(cm,V,True,extra=box(cell)); fix(cm,m,pats,rev); Z=deliv(cm,m,b); T=sorted(Z,reverse=rev); h=m.model(True); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); row={}; leaves=[]; pruned=[]; k0=0
    for t in T: row[t]=h.getNumRow(); h.addRow(0.,float(len(Z[t])),len(Z[t]),np.array(Z[t],np.int32),np.ones(len(Z[t])))
    def rec(bits):
        nonlocal k0
        k0+=1; h.run(); st=h.modelStatusToString(h.getModelStatus()); assert st in('Optimal','Infeasible'),st; v=h.getInfo().objective_function_value if st=='Optimal' else -1e9
        if v<cut-.01: pruned.append((bits,round(v,2))); return
        if len(bits)==len(T): leaves.append((bits,round(v,2))); return
        t=T[len(bits)]; w=float(len(Z[t])); yu=float(m.u[m.y[b,t]])
        h.changeRowBounds(row[t],0.,0.); rec(bits+'0'); h.changeRowBounds(row[t],1.,w); h.changeColBounds(m.y[b,t],0.,0.); rec(bits+'1'); h.changeRowBounds(row[t],0.,w); h.changeColBounds(m.y[b,t],0.,yu)
    rec(''); return dict(leaves=leaves,pruned=pruned,lps=k0,t=round(time.time()-t0,1),periods=T)
def leaf(n,V,cut,cell,pats,rev,tl,seed,tag):
    t0=time.time(); cm=getcm(n); m=build(cm,V,True,extra=box(cell)); fix(cm,m,pats,rev); e,x,_=escape(m,cut); h=m.model()
    for k,v in (('output_flag',False),('time_limit',tl),('random_seed',seed),('threads',1),('mip_rel_gap',0.),('mip_abs_gap',.01),('mip_allow_restart',False)): h.setOptionValue(k,v)
    s=highspy.HighsSolution(); s.col_value=list(x); h.setSolution(s); h.run(); q=h.getInfo(); st=h.modelStatusToString(h.getModelStatus()); x=np.array(h.getSolution().col_value); fn=None
    if len(x) and x[e]<.5: f,z=plan(cm,m,x); fn='runs/imp_%s_pg%s.npz'%(n,tag); np.savez(fn,f=f,z=z,v=q.objective_function_value)
    ev=float(x[e]) if len(x) else None
    if st=='Optimal' and x[e]>.5: st='Cutoff' if q.mip_dual_bound<=cut+.02 else 'Unclear'      # the proof is the solver's bound; 'Unclear' is treated like a time limit
    return dict(st=st,obj=round(q.objective_function_value,4),ub=round(q.mip_dual_bound,4),nodes=int(q.mip_node_count),t=round(time.time()-t0,1),plan=fn,seed=seed,e=ev,odd=None if st!='Cutoff' or abs(q.objective_function_value-cut)<1e-6 else [q.objective_function_value,q.mip_dual_bound])
def ini(): os.nice(3)
def main(a):
    n,tag,V,F,cut,tanks,T0,T1,S0,S1=a[0],a[1],[float(v) for v in a[2].split(',')],[float(v) for v in a[3].split(',')],float(a[4]),[int(v) for v in a[5].split(',')],*[int(v) for v in a[6:10]]
    fn='runs/pg_%s_%s.jsonl'%(n,tag); seed=int(os.environ.get('SEED','1')); tl=float(os.environ.get('TL','400')); tg=float(os.environ.get('TG','60')); rev=os.environ.get('REV')=='1'; first=[int(v) for v in os.environ.get('FIRST','').split(',') if v]
    head=dict(n=n,V=V,fine=F,cut=cut,tanks=tanks,grid=[T0,T1,S0,S1],seed=seed,rev=rev); E={}; R={}; HP={}; HE=set(); hint=os.environ.get('HINT')
    if hint:      # state file of the first pass: only its successful groups are read, as starting split; nothing of it counts as proved here
        head['hint']=hint; h0=[json.loads(l) for l in open(hint)]; assert all(h0[0][k]==head[k] for k in('n','V','fine','cut','tanks','grid','rev'))
        for r in h0[1:]:
            if r['k']=='enum': HE.add(json.dumps([r['cell'],r['pats']]))
            elif r['st'] in('Cutoff','Infeasible'): HP.setdefault(json.dumps([r['cell'],r['pats'][:-1]]),{})[r['pats'][-1][1]]=r['fine']
    if os.path.exists(fn):
        L=[json.loads(l) for l in open(fn)]; assert L[0]==head,(L[0],head)
        for r in L[1:]:
            k=json.dumps([r['cell'],r['pats']]); (E if r['k']=='enum' else R)[(k,r.get('fine',0)) if r['k']=='leaf' else k]=r
        out=open(fn,'a')
    else: out=open(fn,'w'); out.write(json.dumps(head)+'\n'); out.flush()
    cells=[(T,S) for T in rng(T0,T1) for S in rng(S0,S1)]; order={t:i for i,t in enumerate(first)}; pr=lambda c:order.get(c[0][0],50) if c[0][0]==c[0][1] else 99; todo=[]; cnt=dict(leaf=0,cpu=0.,id=0); t00=time.time()
    GR={28:300,29:40,30:16,31:8}      # largest groups of patterns at the start, by S
    def push(kind,cell,pats,fine=0,size=1): cnt['id']+=1; todo.append((pr(cell),0 if fine else 1 if kind=='leaf' else 2,cnt['id'],kind,cell,pats,fine,size))
    def lcp(U):
        p=min(U); q=max(U); return p[:next((i for i in range(len(p)) if p[i]!=q[i]),len(p))]
    def enumd(cell,pats):
        """what remains to do below a cell or below a complete pattern: called at the start and after a listing"""
        q=E.get(json.dumps([cell,pats]))
        if q is None: push('enum',cell,pats); return
        U=[b for b,_ in q['leaves']]; g=GR.get(cell[1][0],8) if not pats else 8
        if HP:      # second pass: start with the groups that the first pass proved
            W=HP.get(json.dumps([cell,pats]),{}); G={}; rest=[]
            for b in U:
                w=next((b[:i] for i in range(14) if b[:i] in W),None)
                if w is not None: G.setdefault(w,[]).append(b)
                elif json.dumps([cell,pats+[[tanks[len(pats)],b]]]) in HE: enumd(cell,pats+[[tanks[len(pats)],b]])
                else: rest.append(b)
            for w,B in G.items(): group(cell,pats,lcp(B),W[w])
            U=rest
        part(cell,pats,U,g)
    def part(cell,pats,U,g):
        """groups of at most g patterns with a common beginning"""
        st=['']
        while st:
            p=st.pop(); W=[b for b in U if b.startswith(p)]
            if not W: continue
            if len(W)<=g: group(cell,pats,lcp(W))
            else: st+=[p+'0',p+'1']
    def group(cell,pats,p,fine=0):
        """group of all patterns that begin with p (p: longest common beginning of the patterns left): called at the start and after a result"""
        U=[b for b,_ in E[json.dumps([cell,pats])]['leaves'] if b.startswith(p)]; assert U and p==lcp(U); full=pats+[[tanks[len(pats)],p]]; r=R.get((json.dumps([cell,full]),fine))
        if r is None:
            if any((R.get((json.dumps([cell,pats+[[tanks[len(pats)],p[:i]]]]),x)) or dict(st=''))['st'] in('Cutoff','Infeasible') for i in range(len(p)) for x in(0,1)): return      # lies in a larger group that is proved
            push('leaf',cell,full,fine,len(U)); return
        if r['st'] in('Cutoff','Infeasible'): return
        if r['st']=='Optimal':
            if not fine and r['ub']>cut+.02: group(cell,pats,p,1)
            return
        assert r['st'] in('Time limit reached','Unclear'),r
        if fine: print('OPEN: time limit with fine thresholds',cell,full,flush=True)
        elif len(U)>1:
            part(cell,pats,U,max(1,len(U)//4))
        else: assert len(full)<len(tanks); enumd(cell,full)      # single pattern: patterns of the next tank
    for c in cells: enumd([list(c[0]),list(c[1])],[])
    todo.sort(); run={}; last=0; ex=ProcessPoolExecutor(8,initializer=ini)
    print(time.strftime('%H:%M'),'start, known',len(E),'cells and splits,',len(R),'leaves; to do',len(todo),flush=True)
    while todo or run:
        try: K=int(open('runs/k_pg_%s_%s.txt'%(n,tag)).read())
        except Exception: K=1
        if os.path.exists('runs/pg_stop_%s_%s'%(n,tag)): K=0
        if K==0 and not run: print('stopped'); return
        todo.sort()
        while len(run)<K and todo:
            _,_,_,kind,cell,pats,fine,size=todo.pop(0); idn='%s_%d_%d'%(tag,seed,len(R)+len(run))
            fu=ex.submit(enum,n,V,cut,cell,pats,tanks[len(pats)],rev) if kind=='enum' else ex.submit(leaf,n,F if fine else V,cut,cell,pats,rev,3400. if fine else tl if size==1 else tg,seed+len(R),idn); run[fu]=(kind,cell,pats,fine)
        done,_=wait(list(run),timeout=20,return_when=FIRST_COMPLETED)
        for fu in done:
            kind,cell,pats,fine=run.pop(fu); r=fu.result(); r.update(k=kind,cell=cell,pats=pats); k=json.dumps([cell,pats]); cnt['cpu']+=r['t']
            if kind=='leaf': r['fine']=fine; r['V']=F if fine else V; R[k,fine]=r; cnt['leaf']+=1
            else: E[k]=r
            out.write(json.dumps(r)+'\n'); out.flush(); enumd(cell,pats) if kind=='enum' else group(cell,pats[:-1],pats[-1][1],fine)
            if kind=='enum' and (r['leaves'] or pats): print(time.strftime('%H:%M'),'cell',cell,pats,'patterns',len(r['leaves']),'closed prefixes',len(r['pruned']),'%.0fs'%r['t'],flush=True)
            if kind=='leaf' and (r['st']=='Unclear' or r.get('odd')): print(time.strftime('%H:%M'),'ODD',cell,pats,fine,r['st'],r['obj'],r['ub'],r.get('odd'),'e',r.get('e'),'seed',r['seed'],flush=True)
            if kind=='leaf' and (r['st']=='Optimal' or fine and r['st']=='Time limit reached' or size==1 and r['st']=='Time limit reached'): print(time.strftime('%H:%M'),'LEAF',cell,pats,'fine' if fine else '',r['st'],r['obj'],r['ub'],'%.0fs'%r['t'],r['plan'],flush=True)
        if time.time()-last>300: last=time.time(); print(time.strftime('%H:%M'),'to do',len(todo),'running',len(run),'leaves done',len(R),'cpu this run %.2f h'%(cnt['cpu']/3600),'now at',sorted({(c[0][0],c[1][0]) for _,c,_,_ in run.values()}),flush=True)
    print('FINISHED',n,tag,'cells',len(cells),'leaves',len(R),'cpu this run %.2f h'%(cnt['cpu']/3600),flush=True)
if __name__=='__main__': main(sys.argv[1:])
