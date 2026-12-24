"""adaptive partition by transfer counts (T total, S fillings from supply, D deliveries).  python grid.py K 33,34,...   state in runs/tree_NN.json
A cell is a box of count ranges; an unsolved cell is split, so the leaves always cover everything. bound = max over leaves."""
import sys,json,os,re,subprocess,time; os.chdir('.'); sys.path[:0]=['work','.']; INF=9999
from collections import Counter
def counts(n):
    from mpc import CM
    cm=CM('mpbp_'+n); d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/mpbp_%s.sol'%n)}; c=Counter('S' if a[1] in cm.D.S else 'B' if a[2] in cm.B else 'D' for a in cm.arcs if d_.get(cm.P.vn[a[4]],0.)>.5); return dict(T=sum(c.values()),S=c['S'],D=c['D']),any(a[1] in cm.B and a[2] in cm.B for a in cm.arcs)
_ev={}
def events(n):
    if n not in _ev:
        from mpc import CM
        cm=CM('mpbp_'+n); _ev[n]=[(s,t) for s in cm.S for t in range(cm.T) if cm.D.sup[s,t]>0]
    return _ev[n]
_md={}
def mand(n):      # delivery events with a positive minimum: each needs at least one transfer
    if n not in _md:
        from mpc import CM
        cm=CM('mpbp_'+n); _md[n]=[(d,t) for d in cm.Dn for t in range(cm.T) if any(cm.P.lb[j]>0 for j in cm.D.ext.get((d,t),[]))]
    return _md[n]
def best(n): return float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1])
def load(n):
    f='runs/tree_%s.json'%n
    if os.path.exists(f):
        t=json.load(open(f)); 
        for c in t['cells']:
            if c['st']=='run': c['st']='open'
        for c in [c for c in t['cells'] if c['st']=='open' and c['lev']>0]:      # parts that failed once are split further instead of repeated with more time
            ch=split(t,c)
            if ch: c['st']='split'; t['cells']+=ch
        return t
    v,bb=counts(n); return dict(n=n,ref=v,hasB=bb,cells=[dict(id=0,T=[0,INF],S=[0,INF],D=[0,INF],ub=1e99,st='split',lev=0)],next=1)
def split(t,c):
    dims=['T','S']+(['D'] if t['hasB'] else []); w={d:c[d][1]-c[d][0] for d in dims}; op=[d for d in dims if w[d]>0]
    if not op:      # all counts fixed: one filling more than supply events -> split by the event that is served twice
        EV=events(t['n'])
        if 'X' in c or c['S'][0]<=len(EV):      # next: number of transfers between tanks up to the last supply period
            nb=c['T'][0]-c['S'][0]-c['D'][0]
            if 'Y' in c or not t['hasB'] or nb<3:
                ME=mand(t['n'])
                if 'W' in c or not t['hasB'] or c['D'][0]<=len(ME): return []
                out=[]
                for i in range(len(ME)+1):
                    q=dict(id=t['next'],T=c['T'],S=c['S'],D=c['D'],ub=c['ub'],st='open',lev=0,par=c['id'],W=','.join(['D_%s_%s:1:1'%e for e in ME[:i]]+(['D_%s_%s:2:99'%ME[i]] if i<len(ME) else []))); t['next']+=1; out.append(q)
                    for z in 'XY':
                        if z in c: q[z]=c[z]
                return out
            k=max(e[1] for e in EV); R=[(0,1)]+[(v,v) for v in range(2,min(nb,6))]+([(6,nb)] if nb>=6 else [(nb,nb)] if nb>=2 else []); R=[r for i,r in enumerate(R) if r not in R[:i]]; assert [v for lo,hi in R for v in range(lo,hi+1)]==list(range(nb+1)),(nb,R); out=[]
            for lo,hi in R:
                q=dict(id=t['next'],T=c['T'],S=c['S'],D=c['D'],ub=c['ub'],st='open',lev=0,par=c['id'],Y='BE%d:%d:%d'%(k,lo,hi)); t['next']+=1; out.append(q)
                if 'X' in c: q['X']=c['X']
            return out
        out=[]
        for i,e in enumerate(EV): out.append(dict(id=t['next'],T=c['T'],S=c['S'],D=c['D'],ub=c['ub'],st='open',lev=0,par=c['id'],X=('S_%s_%s:2:2'%e if c['S'][0]==len(EV)+1 else ','.join(['S_%s_%s:1:1'%q for q in EV[:i]]+['S_%s_%s:2:99'%e])))); t['next']+=1
        return out
    d=max(op,key=lambda d:(min(w[d],50),-dims.index(d))); a,b=c[d]; v=t['ref'][d]
    if a<=v<=b and (a<v or b>v):
        if a==0 and b==INF: R=[(0,v-3),(v-2,v-1),(v,v),(v+1,v+2),(v+3,INF)]
        else: R=[(a,v-1),(v,v),(v+1,b)]
    elif b==INF: R=[(a,a+1),(a+2,INF)]
    elif a==0: R=[(0,b-2),(b-1,b)]
    else: m=(a+b)//2; R=[(a,m),(m+1,b)]
    out=[]
    for lo,hi in R:
        if lo<=hi: q=dict(id=t['next'],T=c['T'],S=c['S'],D=c['D'],ub=c['ub'],st='open',lev=0,par=c['id']); q[d]=[lo,hi]; t['next']+=1; out.append(q)
    return out
def save(t): json.dump(t,open('runs/tree_%s.tmp'%t['n'],'w')); os.replace('runs/tree_%s.tmp'%t['n'],'runs/tree_%s.json'%t['n'])
def info(t):
    b=best(t['n']); L=[c for c in t['cells'] if c['st'] in ('open','run')]; u=max([c['ub'] for c in t['cells'] if c['st']!='split']+[b]); return 'mpbp_%s best %.4f bound %.4f gap %.2e open cells %d done %d'%(t['n'],b,u if u<1e98 else float('inf'),(u-b)/abs(b),len(L),sum(c['st']=='done' for c in t['cells']))
def tlim(t,c):
    dims=['T','S']+(['D'] if t['hasB'] else []); wide=any(c[d][0]!=c[d][1] for d in dims); return (500 if wide else 1500)*4**c['lev']
def main(K,names):
    TR={n:load(n) for n in names}; run={}; env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    for t in TR.values():
        if len(t['cells'])==1: t['cells']+=split(t,t['cells'][0]); save(t)
    while True:
        if os.path.exists('runs/gk.txt'): K=int(open('runs/gk.txt').read())
        order=[n for n in open('runs/gorder.txt').read().split() ] if os.path.exists('runs/gorder.txt') else names
        for n in order:
            if n not in TR: 
                TR[n]=load(n); t=TR[n]
                if len(t['cells'])==1: t['cells']+=split(t,t['cells'][0]); save(t)
        for p in [p for p in run if p.poll() is not None]:
            n,c,fn,t0=run.pop(p); t=TR[n]; txt=open(fn).read(); m=re.search(r'^RESULT \S+ (\w+) bound (\S+) best known (\S+)',txt,re.M)
            if not m: c['st']='open'; c['err']=c.get('err',0)+1; assert c['err']<4,(fn,txt[-500:]); continue
            st,b,bk=m.group(1),float(m.group(2)),float(m.group(3)); cut=bk-5e-5*abs(bk)
            if st=='infeasible': c['ub']=min(c['ub'],cut); c['st']='done'
            elif st=='optimal': c['ub']=min(c['ub'],b); c['st']='done'
            else:
                assert st=='timelimit',(fn,st); c['ub']=min(c['ub'],b); ch=split(t,c)
                if ch: c['st']='split'; t['cells']+=ch
                else: c['lev']+=1; c['st']='open'
            save(t); print(time.strftime('%H:%M'),'cell',c['id'],{d:c[d] for d in 'TSD'},c.get('X','')+' '+c.get('Y','')+' '+c.get('W','')[-10:],st,'%.2f'%c['ub'],'|',info(t),flush=True)
        while len(run)<K:
            cand=None
            for n in order:
                t=TR[n]; b=best(n); L=[]
                for c in t['cells']:
                    if c['st']=='open':
                        if c['ub']<=b+5e-5*abs(b): c['st']='done'; save(t); continue
                        L.append(c)
                if L: cand=(n,min(L,key=lambda c:(c['lev'],-min(c['ub'],1e9),c['id']))); break
            if cand is None: break
            n,c=cand; t=TR[n]; c['st']='run'; fn='runs/G%s_%d_%d.log'%(n,c['id'],c['lev']); fx='fix='+','.join('%s:%d:%d'%(d,*c[d]) for d in ('T','S','D') if c[d]!=[0,INF])+(','+c['X'] if 'X' in c else '')+(','+c['Y'] if 'Y' in c else '')+(','+c['W'] if 'W' in c else ''); p=subprocess.Popen(['nice','-n','3','.venv/bin/python','-u','work/mpc.py','mpbp_'+n,str(tlim(t,c)),str(51+c['id']),'np','sh','v','par:propagating/obbt/freq=-1','par:separating/rlt/freq=-1']+([fx] if fx!='fix=' else []),stdout=open(fn,'w'),stderr=subprocess.STDOUT,env=env); run[p]=(n,c,fn,time.time())
        time.sleep(1)
if __name__=='__main__':
    if sys.argv[1]=='info':
        import glob
        for f in sorted(glob.glob('runs/tree_*.json')): print(info(json.load(open(f))))
    else: main(int(sys.argv[1]),sys.argv[2].split(','))
