"""which count is best to split on?  python dimtest.py NN 'fix of the part' SECONDS PROCS dims...   every dim: pieces around the count of the best point; result = worst bound over the pieces, number finished"""
import sys,re,subprocess,os,time; sys.path[:0]=['work','.']
from mpc import CM
n,fx,tl,K=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); dims=sys.argv[5:]; cm=CM('mpbp_'+n); D=cm.D; d_={l.split()[0]:float(l.split()[1]) for l in open('work/sol/mpbp_%s.sol'%n)}
A=[('S' if a[1] in D.S else 'B' if a[2] in cm.B else 'D',a[3]) for a in cm.arcs if d_.get(cm.P.vn[a[4]],0)>.5]; cnt=lambda d:sum(k==d[0] and (len(d)==1 or t<=int(d[2:])) for k,t in A); J=[]; print('best point',{d:cnt(d) for d in dims},flush=True)
for d in dims:
    v=cnt(d); R=[(0,v-2),(v-1,v-1),(v,v),(v+1,v+1),(v+2,9999)]; J+=[(d,lo,hi) for lo,hi in R if 0<=lo<=hi]
run={}; res={}; env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
while J or run:
    while J and len(run)<K: d,lo,hi=J.pop(0); fn='runs/dt_%s_%s_%d.log'%(n,d,lo); run[subprocess.Popen(['nice','-n','2',sys.executable,'-u','work/mpc.py','mpbp_'+n,tl,'7','np','sh','cum','v','par:propagating/obbt/freq=-1','par:separating/rlt/freq=-1','fix=%s,%s:%d:%d'%(fx,d,lo,hi)],stdout=open(fn,'w'),stderr=subprocess.STDOUT,env=env)]=(d,lo,hi,fn)
    for p in [p for p in run if p.poll() is not None]:
        d,lo,hi,fn=run.pop(p); m=re.search(r'^RESULT \S+ (\w+) bound (\S+).*? (\d+)s ',open(fn).read(),re.M); res.setdefault(d,[]).append((lo,hi,'ruled out %ss'%m.group(3) if m.group(1)=='infeasible' else m.group(1)[:7]+' '+m.group(2)) if m else (lo,hi,'?'))
        if not any(q[0]==d for q in run.values()) and not any(j[0]==d for j in J): print(d,sorted(res[d]),flush=True)
    time.sleep(.5)
