"""every row, bound and the objective of the basic model (cls.buildc, no quality, without the earliest-schedule rule) is implied by the linear part of the ORIGINAL .nl file, once the late fillings are left out (dominance).
For every row the largest violation over the original linear rows is computed: linear program first, integer program if that is not enough.
python work/own_rows.py 0/20      part 0 of 20 of the rows (0/20 to 19/20 cover all); fen:0/3, fen:1/3 and fen:2/3: the inequalities of fen_21.jsonl"""
import sys,time,json,os; sys.path[:0]=['work','.']
from cls import *; from own_nl import NL; import common; import highspy
N=NL(common.NL+'mpbp_21.nl'); cm=CM('mpbp_21'); D=cm.D; La=layers(cm); Lt=latest(cm); t0=time.time(); inf=1e30
m=buildc(cm,'0',sh=False); keep=set(m.keep)
o=H(); 
for j in range(N.n): o.var(max(N.lo[j],-inf),min(N.hi[j],inf),0.,0)
lin=0
for c in range(N.m):
    r=N.row(c)
    if any(len(k)>1 for k in r): continue
    k0=r.pop((),0.); o.row([(k[0],v) for k,v in r.items()],max(N.rl[c]-k0,-inf),min(N.ru[c]-k0,inf)); lin+=1
late=[i for i,a in enumerate(cm.arcs) if a[1] in cm.B and a[2] in cm.B and a[3]>Lt[a[2]]]+[i for i,a in enumerate(cm.arcs) if a[1] in cm.S and a[3]>Lt[a[2]]]
for i in late:
    a=cm.arcs[i]
    if a[1] in cm.S: assert not D.sup[a[1],a[3]]>0
    o.row([(a[4],1)],-inf,0); o.row([(a[0],1)],-inf,0)
zv=[a[4] for a in cm.arcs]; assert len(set(zv))==len(cm.arcs) and len({a[0] for a in cm.arcs})==len(cm.arcs)
dead=[i for i in range(len(cm.arcs)) if i not in keep and i not in set(late)]; dead.sort(key=lambda i:cm.arcs[i][3]); MODE=sys.argv[1]
if MODE!='dead':          # proved one after the other by 'rev_rows.py dead'
    for i in dead: a=cm.arcs[i]; o.row([(a[4],1)],-inf,0); o.row([(a[0],1)],-inf,0)
Y={k:o.var(0,1,0.,1) for k in m.y}
for (b,t),v in Y.items():
    I=[cm.arcs[i][4] for i in cm.inA.get((b,t),[])]
    for j in I: o.row([(j,1),(v,-1)],-inf,0)
    o.row([(v,1)]+[(j,-1) for j in I],-inf,0)
MP={m.f[i]:cm.arcs[i][0] for i in m.keep}; MP.update({m.z[i]:cm.arcs[i][4] for i in m.keep}); MP.update({m.inv[k]:D.inv[k] for k in m.inv}); MP.update({m.y[k]:Y[k] for k in m.y}); assert all(j in MP for j in range(len(m.c)))
def mk(ip):
    h=o.model(True); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    if ip:
        for j in zv+list(Y.values()): h.changeColIntegrality(j,highspy.HighsVarType.kInteger)
        h.setOptionValue('mip_rel_gap',0.); h.setOptionValue('time_limit',float(os.environ.get('TLR','30')))
    return h
hl,hi_=mk(False),mk(True); nl=ni=bad=0; worst=0.; seen={}
def mx(E,lim):
    """largest value of the expression E (list of (variable of the original, coefficient)); stops with the linear bound if that is at most lim"""
    global nl,ni
    J=np.array([j for j,_ in E],np.int32)
    for h in (hl,hi_):
        for j,c in E: h.changeColCost(int(j),float(c))
        h.run(); st=h.modelStatusToString(h.getModelStatus()); q=h.getInfo(); v=q.objective_function_value if h is hl else q.mip_dual_bound
        for j,c in E: h.changeColCost(int(j),0.)
        nl+=h is hl; ni+=h is hi_
        if h is hl: assert st=='Optimal',st
        if v<=lim+1e-6*max(1,abs(lim)): return v
    return v
if MODE=='dead':
    for i in dead:
        a=cm.arcs[i]; v=mx([(a[0],1.)],.999); worst=max(worst,v); ok_=v<=.999+1e-6; bad+=not ok_
        if not ok_: print('POSSIBLE',a[1:4],v)
        for h in (hl,hi_): h.changeColBounds(a[0],0.,0.); h.changeColBounds(a[4],0.,0.)          # amount below 1 = the smallest transfer: the transfer is off; used for the later ones
    print('DEAD ARCS',len(dead),'still possible',bad,'largest amount %.2e'%worst,'LPs',nl,'IPs',ni,'%.0fs'%(time.time()-t0)); sys.exit()
if MODE[:3]=='fen':          # fen:K/N  the valid inequalities of the single first-layer tanks (fen_21.jsonl) follow from the original linear rows
    k_,n_=map(int,MODE[4:].split('/')); hi_.setOptionValue('time_limit',float(os.environ.get('TLF','90'))); L=[json.loads(l) for l in open('work/fen_21.jsonl')][k_::n_]; L=[q for q in L if not os.environ.get('RHS') or abs(q['r']-float(os.environ['RHS']))<1e-9]
    for q in L:
        b=q['b']; E=[((Y[b,k] if n=='y' else D.inv[b,k] if n=='I' else cm.arcs[k][0] if n=='f' else cm.arcs[k][4]),c) for n,k,c in q['c']]; v=mx(E,q['r']); ok_=v<=q['r']+1e-6; bad+=not ok_; worst=max(worst,v-q['r'])
        if not ok_: print('NOT SHOWN',b,'bound',v,'right side',q['r'],flush=True)
    print('INEQUALITIES',MODE,len(L),'not shown',bad,'largest excess %.2e'%worst,'%.0fs'%(time.time()-t0)); sys.exit()
part=[int(v) for v in sys.argv[1].split('/')]; jobs=[]
for r in range(len(m.rl)):
    a,b=m.st[r],m.st[r+1]; E={}
    for j,c in zip(m.ix[a:b],m.v[a:b]): E[MP[j]]=E.get(MP[j],0.)+c
    if m.ru[r]<1e20: jobs.append(('row %d <='%r,list(E.items()),m.ru[r]))
    if m.rl[r]>-1e20: jobs.append(('row %d >='%r,[(j,-c) for j,c in E.items()],-m.rl[r]))
for j in range(len(m.c)): jobs+=[('bound up %d'%j,[(MP[j],1.)],m.u[j]),('bound low %d'%j,[(MP[j],-1.)],-m.l[j])]
ob={}; 
for j,c in N.G: ob[j]=ob.get(j,0.)+c
assert all(not k for k in N.obj) ; k0=sum(N.obj.values())
for j,c in enumerate(m.c):
    if c: ob[MP[j]]=ob.get(MP[j],0.)-c
ob=[(j,c) for j,c in ob.items() if abs(c)>1e-12]; jobs+=[('objective: original at most the model',ob,-k0)]
print('original linear rows',lin,'rows of the model',len(m.rl),'questions',len(jobs),'late transfers',len(late),'dead arcs',len(dead),'objective difference terms',len(ob),flush=True)
if os.environ.get('ONLY'): jobs=[q for q in jobs if q[0] in os.environ['ONLY'].split(',')]; print('only',[q[0] for q in jobs])
for w,E,lim in jobs[part[0]::part[1]]:
    v=mx(E,lim); worst=max(worst,v-lim)
    if v>lim+1e-6*max(1,abs(lim)): bad+=1; print('NOT IMPLIED (or no answer in 30 s)',w,E[:12],v,lim,flush=True) if bad<15 else None
print('PART',part,'done',len(jobs[part[0]::part[1]]),'not implied',bad,'largest excess %.2e'%worst,'LPs',nl,'IPs',ni,'%.0fs'%(time.time()-t0))
