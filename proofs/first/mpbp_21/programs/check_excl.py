"""control of the exclusions of a state file of ctree.py by a second computation: the exclusions that are new at a node are taken in their order; the linear program of the node (probe.lpm without quality, else probe.lpq with it) is solved again from nothing with the EXCLUDED side switched on, by another algorithm (interior point or primal simplex) and WITHOUT the option objective_bound.  Its maximum must be at most the target.
python work/check_excl.py NN STATE SECONDS SEED     env FEN MCT as in the series, TOL (1e-4), WIDEN (0): every row of the linear program is widened by so much, and TOL applies on top; ALL=1: every exclusion of the file, one after the other (PART=i/k: only every k-th part, starting with i), no time limit; IMP=1: only exclusions whose other side is reported as impossible"""
import sys,os,json,time,random; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
from cls import *
import probe, ctree as X
n,fn,tl,seed=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); cm=CM('mpbp_'+n); tol=float(os.environ.get('TOL','1e-4')); L=[json.loads(l) for l in open(fn)]; cut=L[0]['cut']; lev=L[0]['levels'][0].split('|'); rng=random.Random(seed); t0=time.time(); K=[]; last={}
odd=0
for r in L[1:]:          # new exclusions of every record: what is not in the last list of the same part or of the part above; a list that does not continue the one above (part computed anew) is taken from its beginning
    t=tuple(r['T']); up=' '.join(r['p'].split()[:-1]); pre=last.get((t,r['p'])) or (last.get((t,up)) if r['p'] else None) or []; fx=probe.unpack(r.get('fx','')) if r.get('fx') else []
    if not fx: continue
    if fx[:len(pre)]!=pre: odd+=1; pre=[]
    if len(fx)>len(pre): K.append((r,pre,fx[len(pre):]))
    last[t,r['p']]=fx
WID=float(os.environ.get('WIDEN','0')); IMP=os.environ.get('IMP')=='1'; print('exclusions in the file',sum(len(x[2]) for x in K),'in',len(K),'records; smallest range of a free variable',min(u-l for l,u in (lambda m:zip(m.l,m.u))(probe.lpq(cm,[47,47],X.parse('E.0.5=1'),lev,X.vvd(os.environ.get('MCT','')))) if u>l),flush=True)
def bound(m,fixed,k,i,side,alg,wid=None):
    for k_,i_,c in fixed: v=m.z[i_] if k_=='z' else m.y[tuple(i_)]; m.l[v],m.u[v]=(1.,1.) if c else (0.,0.)
    v=m.z[i] if k=='z' else m.y[tuple(i)]; m.l[v],m.u[v]=float(side),float(side); w=WID if wid is None else wid
    if w: m.rl=[x-w for x in m.rl]; m.ru=[x+w for x in m.ru]
    h=m.model(True)
    for a,b in (('output_flag',False),('threads',1),('random_seed',seed))+((('solver','ipm'),) if alg else (('solver','simplex'),('simplex_strategy',4))): h.setOptionValue(a,b)
    h.run(); s=h.modelStatusToString(h.getModelStatus()); return -1e30 if s=='Infeasible' else h.getInfo().objective_function_value if s=='Optimal' else 1e30
ALL=os.environ.get('ALL')=='1'; i0,k0=map(int,os.environ.get('PART','0/1').split('/')); todo=K[i0::k0]; ok=bad=qual=inf_=0; worst=-1e30; nodes=0; other=0
while todo if ALL else time.time()-t0<tl:
    r,pre,new=todo.pop(0) if ALL else rng.choice(K); A=X.parse(r['p']); nodes+=1
    for j in (range(len(new)) if ALL else sorted(rng.sample(range(len(new)),min(4,len(new))))):
        k,i,c=new[j]; fixed=pre+new[:j]; alg=rng.random()<.5
        if IMP and bound(probe.lpm(cm,r['T'],A),fixed,k,i,1-c,alg,0.)>-1e29: continue
        b=bound(probe.lpm(cm,r['T'],A),fixed,k,i,1-c,alg); o=bound(probe.lpm(cm,r['T'],A),fixed,k,i,c,alg) if rng.random()<(.02 if ALL else .3) else None; other+=o is not None and o>cut
        if b>cut+tol: qual+=1; b=bound(probe.lpq(cm,r['T'],A,lev,X.vvd(r.get('vv',''))),fixed,k,i,1-c,alg)
        if b>cut+tol: bad+=1; print('NOT CONFIRMED',r['p'][-80:],k,i,c,b,flush=True)
        else: ok+=1; inf_+=b<-1e29; worst=max(worst,b)
print('CHECK exclusions computed again'+(' (all)' if ALL else ''),'records whose list does not continue the one above',odd,fn,'nodes',nodes,'of',len(K),'exclusions',ok+bad,'(with quality %d)'%qual,'impossible sides',inf_,'largest bound of an excluded side %.4f'%worst,'target',cut,'not confirmed',bad,'rows widened by',WID,'| kept sides above the target',other,flush=True)
