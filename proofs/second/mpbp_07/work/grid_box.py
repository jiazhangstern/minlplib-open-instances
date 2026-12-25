"""adaptive partition with mpc.py into boxes of counts.  python grid_box.py NN UB0 dim1 dim2 ...   state in runs/treebox_NN.json, slots in runs/gkbox.txt
T = all transfers, S = fillings from supplies, D = deliveries, SEk / BEk / DEk = fillings / transfers between tanks / deliveries up to period k; dims are split in the given order.
an unsolved part is split along one count into pieces that cover its whole range, so the leaves always cover everything (checked by covbox.py from the tree and the logs)"""
import sys,json,os,re,subprocess,time; sys.path[:0]=['work','.']; INF=9999
def best(n): return float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1])
def ref(n,o):
    from mpc import CM
    cm=CM('mpbp_'+n); D=cm.D; d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/mpbp_%s.sol'%n)}; A=[('S' if a[1] in D.S else 'B' if a[2] in cm.B else 'D',a[3]) for a in cm.arcs if d_.get(cm.P.vn[a[4]],0)>.5]
    return {d:len(A) if d=='T' else sum(k==d[0] and (len(d)==1 or t<=int(d[2:])) for k,t in A) for d in o}
def pieces(lo,hi,v):
    if lo==hi: return []
    if lo<=v<=hi: R=[(lo,v-1),(v,v),(v+1,hi)] if hi<INF or lo>0 else [(lo,v-2),(v-1,v-1),(v,v),(v+1,v+1),(v+2,hi)]
    elif hi==INF: R=[(lo,lo),(lo+1,hi)]
    elif lo==0: R=[(lo,hi-1),(hi,hi)]
    else: m=(lo+hi)//2; R=[(lo,m),(m+1,hi)]
    return [r for r in R if lo<=r[0]<=r[1]]
def split(t,c):
    for d in t['order']:
        R=pieces(*c['box'][d],t['ref'][d])
        if len(R)>1:
            out=[]
            for lo,hi in R: b=dict(c['box']); b[d]=[lo,hi]; out.append(dict(id=t['next'],box=b,ub=c['ub'],st='open',lev=0,par=c['id'])); t['next']+=1
            c['dim']=d; return out
    return []
def save(t): f='runs/treebox_%s'%t['n']; json.dump(t,open(f+'.tmp','w')); os.replace(f+'.tmp',f+'.json')
def info(t):
    b=best(t['n']); L=[c for c in t['cells'] if c['st'] in('open','run')]; u=max([c['ub'] for c in t['cells'] if c['st']!='split']+[b]); return 'mpbp_%s best %.4f bound %.4f gap %.2e open cells %d done %d'%(t['n'],b,u,(u-b)/abs(b),len(L),sum(c['st']=='done' for c in t['cells']))
def main(n,ub0,order):
    f='runs/treebox_%s.json'%n
    if os.path.exists(f):
        t=json.load(open(f))
        for c in t['cells']:
            if c['st']=='run': c['st']='open'
    else: t=dict(n=n,tag='H',extra=['th=1e-3','dl=4.5e-5'],ref=ref(n,order),order=order,cells=[dict(id=0,box={d:[0,INF] for d in order},ub=ub0,st='split',lev=0)],next=1); t['cells']+=split(t,t['cells'][0]); save(t)
    if order and t['order']!=order:      # new counts may be appended to a stored tree
        r=ref(n,order); t['order']=order; t['ref'].update({d:v for d,v in r.items() if d not in t['ref']}); [c['box'].setdefault(d,[0,INF]) for c in t['cells'] for d in order]; save(t)
    run={}; env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    while True:
        kf='runs/gkbox_%s.txt'%n; K=int(open(kf if os.path.exists(kf) else 'runs/gkbox.txt').read() or 0)
        for p in [p for p in run if p.poll() is not None]:
            c,fn=run.pop(p); txt=open(fn).read(); m=re.search(r'^RESULT \S+ (\w+) bound (\S+) best known (\S+)',txt,re.M)
            if not m: c['st']='open'; c['err']=c.get('err',0)+1; assert c['err']<4,(fn,txt[-500:]); continue
            st,b,bk=m.group(1),float(m.group(2)),float(m.group(3)); cut=bk-5e-5*abs(bk)
            if st=='infeasible': c['ub']=min(c['ub'],cut); c['st']='done'
            elif st=='optimal' or (st=='duallimit'): c['ub']=min(c['ub'],b); c['st']='done'
            else:
                assert st=='timelimit',(fn,st); c['ub']=min(c['ub'],b); ch=split(t,c)
                if ch: c['st']='split'; t['cells']+=ch
                else: c['lev']+=1; c['st']='open'
            save(t); print(time.strftime('%H:%M'),'cell',c['id'],{d:v for d,v in c['box'].items() if v!=[0,INF]},st,'%.2f'%c['ub'],'|',info(t),flush=True)
        while len(run)<K:
            b=best(n); L=[]
            for c in t['cells']:
                if c['st']=='open':
                    if c['ub']<=b+5e-5*abs(b): c['st']='done'; save(t)
                    else: L.append(c)
            if not L: break
            c=min(L,key=lambda c:(c['lev'],-c['ub'],c['id'])); c['st']='run'; fn='runs/%s%s_%d_%d.log'%(t.get('tag','B'),n,c['id'],c['lev']); w=any(c['box'][d][0]!=c['box'][d][1] for d in t['order'][:2]); fx='fix='+','.join('%s:%d:%d'%(d,*v) for d,v in c['box'].items() if v!=[0,INF])
            p=subprocess.Popen(['nice','-n','3',sys.executable,'-u','work/mpc.py','mpbp_'+n,str((300 if w else 700)*4**c['lev']),str(71+c['id']),'np','sh','cum','v','par:propagating/obbt/freq=-1','par:separating/rlt/freq=-1']+t.get('extra',[])+[fx],stdout=open(fn,'w'),stderr=subprocess.STDOUT,env=env); run[p]=(c,fn)
        if not run and not any(c['st']=='open' for c in t['cells']): save(t); print('FINISHED',info(t),flush=True); return
        time.sleep(1)
if __name__=='__main__': main(sys.argv[1],float(sys.argv[2]),sys.argv[3:])
