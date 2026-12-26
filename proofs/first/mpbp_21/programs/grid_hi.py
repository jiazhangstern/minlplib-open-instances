"""partition of a mpbp relaxation (cls.py, HiGHS) by numbers of transfers.  python work/grid_hi.py NN TAG SPEC CUT TLO THI dim1 dim2 ...
parts: every total T between TLO and THI, and the two rests; an unsolved part is split along the next count.  A part is settled when HiGHS proves that nothing in it is worth more than CUT.
state in runs/hi_NN_TAG.json, logs runs/hi_NN_TAG/ID_LEV.log, number of processes in runs/k_hi.txt (shared by all controllers: runs/k_hi_NN_TAG.txt if it exists)
env: SS (split at the start, see below), TL (seconds per part, default 600), SEED (added to the part number), CLSOPT (more options for cls.py)"""
import sys,json,os,re,subprocess,time; sys.path[:0]=['work','.']; INF=999; FI=[int(v) for v in os.environ.get('FIRST','0:999').split(':')]      # FIRST=lo:hi: parts with T in this range first
from grid_box import pieces
def ref(n,o):
    from mpc import CM
    cm=CM('mpbp_'+n); D=cm.D; fn='work/ref_%s.json'%n
    if os.path.exists(fn): A=json.load(open(fn))
    else: d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/mpbp_%s.sol'%n)}; A=[('S' if a[1] in D.S else 'B' if a[2] in cm.B else 'D',a[3]) for a in cm.arcs if d_.get(cm.P.vn[a[4]],0)>.5]
    if 'ph' in os.environ.get('CLSOPT','').split(): Ts=max(t for s in cm.S for t in range(cm.T) if D.sup[s,t]>0); A=[q for q in A if q[1]<=Ts]
    return {d:len(A) if d=='T' else sum(k==d[0] and (len(d)==1 or t<=int(d[1:])) for k,t in A) for d in o}
def save(t): f=t['file']; json.dump(t,open(f+'.tmp','w')); os.replace(f+'.tmp',f)
def info(t):
    L=[c for c in t['cells'] if c['st'] in('open','run')]; u=max([c['ub'] for c in t['cells'] if c['st']!='split']); return '%s bound %.3f open %d done %d'%(t['key'],u,len(L),sum(c['st']=='done' for c in t['cells']))
def main(n,tag,spec,cut,tlo,thi,order):
    key='%s_%s'%(n,tag); f='runs/hi_%s.json'%key; os.makedirs('runs/hi_'+key,exist_ok=True); tl=float(os.environ.get('TL','600')); sd=int(os.environ.get('SEED','100')); xo=os.environ.get('CLSOPT','').split()
    if os.path.exists(f):
        t=json.load(open(f)); assert t['cut']==cut and t['spec']==spec and t['opt']==xo
        for c in t['cells']:
            if c['st']=='run': c['st']='open'
        if order!=t['order']: t['order']=order; t['ref']=ref(n,order); [c['box'].setdefault(d,[0,INF]) for c in t['cells'] for d in order]
    else:
        t=dict(file=f,key=key,n=n,spec=spec,cut=cut,opt=xo,order=order,ref=ref(n,['T']+order),cells=[],next=0)
        for lo,hi in [(k,k) for k in range(tlo,thi+1)]+[(0,tlo-1),(thi+1,INF)]: t['cells'].append(dict(id=t['next'],box=dict({'T':[lo,hi]},**{d:[0,INF] for d in order}),ub=1e9,st='open',lev=0,par=None)); t['next']+=1
        if 'SS' in os.environ:      # SS=S:lo:hi:T0:T1  parts with T in T0..T1 are split at once by every single value lo..hi of a count and the two rests
            d,lo,hi,t0,t1=os.environ['SS'].split(':'); lo,hi=int(lo),int(hi)
            for c in list(t['cells']):
                if int(t0)<=c['box']['T'][0]==c['box']['T'][1]<=int(t1):
                    c['st']='split'
                    for r in [(0,lo-1)]+[(k,k) for k in range(lo,hi+1)]+[(hi+1,INF)]: t['cells'].append(dict(id=t['next'],box=dict(c['box'],**{d:list(r)}),ub=1e9,st='open',lev=0,par=c['id'])); t['next']+=1
        save(t)
    run={}
    while True:
        kf='runs/k_hi_%s.txt'%key; K=int(open(kf if os.path.exists(kf) else 'runs/k_hi.txt').read() or 0)
        for p in [p for p in run if p.poll() is not None]:
            c,fn=run.pop(p); txt=open(fn).read(); m=re.search(r"^RESULT .*\] seed \d+ cols \d+ rows \d+ (.+?) obj (\S+) bound (\S+) nodes",txt,re.M)
            if not m: c['st']='open'; c['err']=c.get('err',0)+1; assert c['err']<4,(fn,txt[-500:]); continue
            st,b=m.group(1),float(m.group(3))
            if st=='Infeasible': c['ub']=min(c['ub'],cut); c['st']='done'
            elif st=='Optimal': c['ub']=min(c['ub'],max(cut,b)); c['st']='sol'       # something better than CUT exists in the relaxation
            else:
                assert st=='Time limit reached',(fn,st); c['ub']=min(c['ub'],max(b,cut)); ch=[]
                for d in t['order']:
                    R=pieces(*c['box'][d],t['ref'][d])
                    if len(R)>1:
                        for lo,hi in R: bx=dict(c['box']); bx[d]=[lo,hi]; ch.append(dict(id=t['next'],box=bx,ub=c['ub'],st='open',lev=0,par=c['id'])); t['next']+=1
                        break
                if ch: c['st']='split'; t['cells']+=ch
                else: c['lev']+=1; c['st']='open'
            c['log']=fn; save(t); print(time.strftime('%H:%M'),'part',c['id'],{d:v for d,v in c['box'].items() if v!=[0,INF]},st,'%.2f'%c['ub'],'%.0fs'%(time.time()-c.pop('t0')),'|',info(t),flush=True)
        while len(run)<K:
            L=[c for c in t['cells'] if c['st']=='open']
            if not L: break
            c=min(L,key=lambda c:(c['lev'],not(FI[0]<=c['box']['T'][0]<=FI[1]),len([d for d,v in c['box'].items() if v!=[0,INF]]),abs(c['box']['T'][0]-t['ref']['T']) if c['box']['T'][1]==c['box']['T'][0] else 99,c['id'])); c['st']='run'; c['t0']=time.time(); fn='runs/hi_%s/%d_%d.log'%(key,c['id'],c['lev'])
            p=subprocess.Popen(['nice','-n','3',sys.executable,'-u','work/cls.py',n,str(tl*4**c['lev']),str(sd+c['id']),spec,'v','cut=%r'%cut]+['%s:%d:%d'%(d,*v) for d,v in c['box'].items() if v!=[0,INF]]+xo,stdout=open(fn,'w'),stderr=subprocess.STDOUT,env=dict(os.environ,TAG='%s_%d'%(tag,c['id']))); run[p]=(c,fn)
        if not run and not any(c['st']=='open' for c in t['cells']): save(t); print('FINISHED',info(t),[(c['id'],c['box'],c['ub']) for c in t['cells'] if c['st']=='sol'],flush=True); return
        time.sleep(1)
if __name__=='__main__': a=sys.argv; main(a[1],a[2],a[3],float(a[4]),int(a[5]),int(a[6]),a[7:])
