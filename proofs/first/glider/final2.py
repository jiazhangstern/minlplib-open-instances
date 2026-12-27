"""final2.py N [NPROC] [SUMMARY] [POLYDIR]: is every step length h > 0 covered by a proof x_N < TARGET = best (1+1e-4) or by a proof that no trajectory exists?   Everything except the gl11 slices is run again here.
 (1) small h: smallh.py;  (2) h >= 640.7: poly/y2 640.65 886 (it prints 640.650001 because of upward rounding; the slices overlap it) and gl11 --hmax 885;  (3) polynomial value functions: poly/pv on poly/cert/pN_*.txt (with poly/y2 A B 1e8 C0MAX where only small c_0 is taken);
 (4) RESULT lines of gl11 in SUMMARY."""
import re,sys,subprocess,os,glob
from concurrent.futures import ThreadPoolExecutor
N=int(sys.argv[1]); np_=int(sys.argv[2]) if len(sys.argv)>2 else 2; sm=sys.argv[3] if len(sys.argv)>3 else 'sl/summary.txt'; pd=sys.argv[4] if len(sys.argv)>4 else 'q'; BEST={100:983842.2578,200:2420803.4572,400:3919914.5622}[N]; TG=BEST*(1+1e-4)/1e3; LO={100:381.,200:528.5,400:536.}[N]; py=sys.executable; Y2LO='640.65'; S=[]
run=lambda *a,**k: subprocess.run([str(t) for t in a],capture_output=True,text=True,**k).stdout.strip()
o=run(py,'smallh.py',N,repr(TG*1e3),repr(LO)); print(o); assert o.split('\n')[-1].endswith('PROVED') and 'NOT' not in o and 'stops' not in o
o=run('./gl11','--hmax','885').split('\n')[-1]; print(o); assert o.startswith('PROVED: no trajectory')
o=run(pd+'/y2',Y2LO,'886'); print(o); assert o.startswith('PROVED: no trajectory') and 'c_0>=0 ' in o; S.append((float(re.search(r'any ([\d.]+) <=',o)[1]),886.-1e-5,-1.,'impossible'))
import srange,srange2
def rng(a,b): R=max(srange.top(a+(b-a)*i/8,a+(b-a)*(i+1)/8) for i in range(8)); return int(R*1e4+1)/1e4
def poly(f):
    l=f[:-4]+'.log'; q=open(l).read() if os.path.exists(l) else ''
    if not re.search(r'^PROVED',q,re.M): return None
    h=open(f).readline().split(); a,b=float(h[2]),float(h[3]); assert int(h[0])==N; c0=float(re.search(r'c_0 <= ([\d.]+)',q)[1]); g=re.search(r'GAP ([\d.]+)',q); t=''
    if c0<1.39:
        c0=round(c0,4); t=run(pd+'/y2',repr(a-1e-4),repr(b+1e-4),'100000000',repr(c0)); assert t.startswith('PROVED: no trajectory'),t; t=' (c_0 >= %g impossible, y2)'%c0
    else: c0=1.4000000001
    o=run(pd+'/pv',f,repr(TG),repr(rng(a,b)),g[1] if g else '.03',repr(c0),repr(int(srange2.beta(a,b)*1e6)/1e6)); ok=o.startswith('PROVED'); return a,b,float(re.search(r'x_N <= ([\d.]+)',o)[1]) if ok else 1e9,'polynomial'+t if ok else 'POLYNOMIAL FAILED '+o
with ThreadPoolExecutor(np_) as ex: S+=[r for r in ex.map(poly,sorted(glob.glob(pd+'/cert/p%d_*.txt'%N))) if r]
for l in open(sm):
    m=re.search(r'^(\S+) OK .*target ([\d.]+) RESULT N (\d+) h in \[([\d.]+), ([\d.]+)\].*<= ([-\d.]+) km',l)
    if m and int(m[3])==N: 
        assert abs(float(m[2])-TG)<1e-5; t=''; c=re.search(r'C0MAX ([\d.]+)',l)
        if c and float(c[1])<1.4: c0=repr(round(float(c[1]),6)-1e-6); t=run(pd+'/y2',repr(float(m[4])-1e-4),repr(float(m[5])+1e-4),'100000000',c0); assert t.startswith('PROVED: no trajectory'),t; t=' (c_0 >= %s impossible, y2)'%c0
        S.append((float(m[4]),float(m[5]),float(m[6]),'cells '+m[1]+t))
S.sort(); x=LO; ok=True; mx=0
for a,b,v,t in S:
    if v>=TG: print('  not used:',a,b,v,t); continue
    print('  [%.6f, %.6f] %s %s'%(a,b,'<= %.6f km'%v if v>0 else '',t))
    if a>x: print('GAP',x,a); ok=False
    x=max(x,b); mx=max(mx,v)
if x<885: print('GAP',x,885.); ok=False
print('N %d: %d pieces, largest bound %.6f km, best point %.6f km, relative gap %.3e, target %.6f'%(N,len(S),mx,BEST/1e3,max(mx/(BEST/1e3)-1,0),TG)); print('COVERED: every h > 0' if ok else 'NOT covered')
