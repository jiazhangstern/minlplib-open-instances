"""answers excluded by the small linear program (no quality, with the inequalities of FEN): for every filling and every single transfer (between any two nodes) the linear bound with it switched on, and off, is compared with CUT; a side whose bound is at most CUT cannot contain anything better and the other side is fixed.  Repeated until nothing changes.
python work/probe.py NN CUT T 'answers'"""
import sys,os,time; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
from cls import *
import esc30, fenchel, case30 as C
def lpm(cm,T,A):
    P_=[k[2:] for k,c in A if k[0]=='R' and c=='1']; A=[q for q in A if q[0][0] in 'YZD']; m=esc30.model(cm,'0',['T:%d:%d'%tuple(T)]); m.thr={}; m.QI={}; C.fixer(cm,A)(m); B1,FT,lim,Lt=C.info(cm)
    for b,t in P_:
        late=t>max(FT[b]); m.row([(m.z[i],1) for (b_,t_),J in m.OUT.items() if b_==b and (t_==t or late and t_>t) for i in J],1,inf)
        if not late and (b,t) in m.y: m.u[m.y[b,t]]=0.
    return m
def lpq(cm,T,A,D,vv):
    """linear program WITH quality: the model of the part itself (general thresholds D, thresholds and rows of single tanks vv, rows of the answers)"""
    cm.VV=vv
    try: m=esc30.model(cm,C.spec(cm,A,D),['T:%d:%d'%tuple(T)],1e-5); C.fixer(cm,A)(m)
    finally: cm.VV={}
    return m
def probe(cm,T,A,cut,limit=40.,rounds=2,verbose=False,pre=(),D=None,vv=None):
    """-> list of ('z',arc,value) and ('y',(b,t),value), linear bound at the end (<= cut: the node is closed), {variable: (bound switched off, bound switched on)} for the open ones.  pre = exclusions already known (from the part above)"""
    t0=time.time(); m=lpm(cm,T,A) if D is None else lpq(cm,T,A,D,vv or {})          # D given: the linear program with quality
    for k,i,c in pre: v=m.z[i] if k=='z' else m.y[tuple(i)]; m.l[v],m.u[v]=(1.,1.) if c else (0.,0.)
    h=m.model(True)
    for k,v in (('output_flag',False),('threads',1),('simplex_strategy',1)): h.setOptionValue(k,v)
    V=[(('z',i),m.z[i]) for i in m.keep if m.u[m.z[i]]>m.l[m.z[i]]]+[(('y',k),v) for k,v in m.y.items() if m.u[v]>m.l[v]]; out=list(pre); G={}; n=rc=0
    def run():
        h.run(); s=h.modelStatusToString(h.getModelStatus())
        if s=='Optimal': return h.getInfo().objective_function_value
        return cut if s in('Infeasible','Bound on objective reached','Objective bound reached') else 1e30
    eps=1e-6
    for r in range(rounds):
        new=0; h.setOptionValue('objective_bound',-inf); base=run()
        if base<=cut+eps: return out,base,{}
        s=h.getSolution(); x=np.array(s.col_value); d=np.array(s.col_dual); rest=[]
        for k,v in V:          # reduced costs first
            if x[v]<1e-9 and base+d[v]<=cut-1e-3: h.changeColBounds(v,0.,0.); out.append((*k,0)); new+=1; rc+=1
            elif x[v]>1-1e-9 and base-d[v]<=cut-1e-3: h.changeColBounds(v,1.,1.); out.append((*k,1)); new+=1; rc+=1
            else: rest.append((k,v))
        V=rest; rest=[]; G={}; h.setOptionValue('objective_bound',cut-.01); W=[(k,v,c) for k,v in V for c in ((1,) if x[v]<.02 else (0,) if x[v]>.98 else (1,0))]; W.sort(key=lambda q:abs(x[q[1]]-q[2])*0+d[q[1]]*(1 if q[2] else -1)); fixed=set()
        for k,v,c in W:
            if v in fixed: continue
            if time.time()-t0>limit: break
            h.changeColBounds(v,float(c),float(c)); g=run(); n+=1
            if g<=cut+eps: h.changeColBounds(v,1.-c,1.-c); out.append((*k,1-c)); new+=1; fixed.add(v)
            else: h.changeColBounds(v,0.,1.); G.setdefault(k,[base,base])[c]=g
        V=[q for q in V if q[1] not in fixed]
        if verbose: print('round',r,'bound %.1f'%base,'fixed',len(out),'(reduced costs %d)'%rc,'open',len(V),'LPs',n,'%.1fs'%(time.time()-t0),flush=True)
        if new<max(3,len(V)//50) or time.time()-t0>limit: break
    h.setOptionValue('objective_bound',-inf); b=run(); return out,b,{k:g for k,g in G.items() if k not in {q[:2] for q in out}} if b>cut+eps else {}
def askq(cm,T,A,D,vv,fx,cut,limit=60.):
    """next question from the linear program WITH quality: every filling and transfer that is undecided in its solution is switched off and on; best product of the two gains; a side whose bound is at most CUT is excluded.  -> bound, question, [bound off, bound on], further exclusions, number of linear programs"""
    t0=time.time(); m=lpq(cm,T,A,D,vv)
    for k,i,c in fx: v=m.z[i] if k=='z' else m.y[tuple(i)]; m.l[v],m.u[v]=(1.,1.) if c else (0.,0.)
    h=m.model(True)
    for k,v in (('output_flag',False),('threads',1),('simplex_strategy',1)): h.setOptionValue(k,v)
    def run():
        h.run(); s=h.modelStatusToString(h.getModelStatus())
        return h.getInfo().objective_function_value if s=='Optimal' else cut if s in('Infeasible','Bound on objective reached','Objective bound reached') else 1e30
    base=run(); x=np.array(h.getSolution().col_value); n=1; B=[]; known={q[0] for q in A}; more=[]
    if not cut<base<1e29: return base,None,None,more,n
    V=[(('Z',)+(lambda a:(a[1],a[3],a[2]))(cm.arcs[i]),m.z[i],('z',i)) for i in m.keep if m.u[m.z[i]]>m.l[m.z[i]]]+[(('Y',)+tuple(k),v,('y',tuple(k))) for k,v in m.y.items() if m.u[v]>m.l[v]]
    V=sorted([q for q in V if .02<x[q[1]]<.98 and q[0] not in known],key=lambda q:abs(x[q[1]]-.5)); h.setOptionValue('objective_bound',cut-.01)
    for k,v,w in V:
        if time.time()-t0>limit: break
        g=[]
        for c in (0.,1.): h.changeColBounds(v,c,c); g.append(max(cut,min(run(),base))); n+=1
        if min(g)<=cut+1e-6: c=int(g[0]<=g[1]); h.changeColBounds(v,float(c),float(c)); more.append((*w,c)); continue          # the side c-1 is excluded
        h.changeColBounds(v,0.,1.); B.append((min(base-g[0],base-g[1])>=1.,(base-g[0]+.5)*(base-g[1]+.5),k,[round(q,1) for q in g]))
    if more: h.setOptionValue('objective_bound',-inf); base=min(base,run())
    if not B: return base,None,None,more,n
    b=max(B,key=lambda q:q[:2]); return base,b[2],b[3],more,n
def question(cm,G,base,cut):
    """next question (as in strong2): both sides must gain; far above the target the best one-sided one about a filling or a supply is good enough"""
    B=[]
    for (k,i),g in G.items():
        a=cm.arcs[i] if k=='z' else None
        if a and a[2] not in cm.B: continue
        g=[min(v,base) for v in g]; B.append(((base-g[0]+.5)*(base-g[1]+.5),min(base-g[0],base-g[1]),('Z',a[1],a[3],a[2]) if a else ('Y',*i),[round(v,1) for v in g]))
    B.sort(key=lambda q:-q[0]); two=[q for q in B if q[1]>=(1. if base-cut>45 else 7.)] or ([q for q in B if q[2][0]=='Y' or q[2][1] in cm.S][:1] if base-cut>45 else [])
    # after a long solve that did not finish: the best question that gains on both sides, however little; a one-sided one would only repeat the long solve
    B.sort(key=lambda q:(-min(q[1],1.),-q[0])); return (two[0][2],two[0][3]) if two else (None,None),(B[0][2] if B else None)
def pack(L): return ','.join(('z%d'%i if k=='z' else 'y%d.%d'%tuple(i))+'-+'[c] for k,i,c in L)
def unpack(s): return [('z',int(v[1:-1]),int(v[-1]=='+')) if v[0]=='z' else ('y',tuple(map(int,v[1:-1].split('.'))),int(v[-1]=='+')) for v in s.split(',') if v]
def fix(m,L):
    for k,i,c in L:
        v=m.z[i] if k=='z' else m.y[tuple(i)]
        if c: m.row([(v,1)],1,inf)          # as a row: the escape model must keep the empty plan
        else: m.u[v]=0.
if __name__=='__main__':
    import ctree as X
    n,cut,T,p=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; cm=CM('mpbp_'+n); L,b,G=probe(cm,[T,T],X.parse(p),cut,verbose=True); assert unpack(pack(L))==L; print('question',question(cm,G,b,cut)); print('on',sum(c for *_,c in L),'off',sum(1-c for *_,c in L),'bound %.2f'%b)
